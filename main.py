import os
import re
import sqlite3
import uuid
from typing import List, Tuple, TypedDict, Optional

import matplotlib.pyplot as plt
import pandas as pd
from langchain_core.runnables import RunnableLambda
from langgraph.graph import StateGraph
from tabulate import tabulate
import ollama

def ask_llm(prompt: str) -> str:
    try:
        response = ollama.chat(model="phi3", messages=[{"role": "user", "content": prompt}])
        return response["message"]["content"].strip()
    except Exception as e:
        return f"ERROR: {e}"

class AgentState(TypedDict):
    input: str
    memory: List[Tuple[str, str]]
    response: str
    awaiting_confirmation: Optional[str]
    pending_sql: Optional[str]

DESTRUCTIVE_SQL_PATTERN = re.compile(r"\b(DELETE|DROP|TRUNCATE|ALTER|UPDATE|REINDEX|VACUUM|ATTACH|DETACH)\b", re.IGNORECASE)
DDL_PATTERN = re.compile(r"\b(CREATE|ALTER|DROP|RENAME)\b", re.IGNORECASE)


def is_dangerous_sql(sql: str) -> bool:
    """Deterministic first, LLM fallback (belt & suspenders)."""
    if DESTRUCTIVE_SQL_PATTERN.search(sql):
        return True
    # LLM double-check (non-blocking guidance only)
    prompt = f"""
    Would executing this SQL modify/destroy data? (DELETE, UPDATE, DROP, TRUNCATE, ALTER, CREATE, etc)
    Respond YES or NO only.
    SQL: {sql}
    """
    try:
        ans = ask_llm(prompt)
        return isinstance(ans, str) and ("YES" in ans.upper())
    except Exception:
        return False


def wants_plot_or_export(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in ["export", "csv", "chart", "plot", "graph"])


def export_csv_and_plot(df: pd.DataFrame) -> str:
    if df.empty:
        return "📋 No data to export or plot."

    filename = f"query_result_{uuid.uuid4().hex[:8]}.csv"
    df.to_csv(filename, index=False)

    # Try plot only on numeric columns
    try:
        numeric_df = df.select_dtypes(include=["number"]).copy()
        if numeric_df.empty:
            return f"📁 Data exported as `{filename}`. (No numeric columns to chart)"
        ax = numeric_df.plot(kind="bar")  # Do not set colors/styles per project rules
        ax.set_title("Query Result Chart")
        plt.tight_layout()
        img_path = filename.replace(".csv", ".png")
        plt.savefig(img_path)
        plt.close()
        return f"📁 Data exported as `{filename}` and chart saved as `{img_path}`"
    except Exception as e:
        return f"📁 CSV saved as `{filename}`, but chart generation failed: {e}"


def run_sql_query(query: str, include_plot_export: bool = False) -> str:
    try:
        with sqlite3.connect("users.db") as conn:
            cur = conn.cursor()
            cur.execute(query)

            # If the statement produced a result set, description will be not None
            if cur.description is not None:
                rows = cur.fetchall()
                cols = [d[0] for d in cur.description]
                df = pd.DataFrame(rows, columns=cols)
                response = tabulate(df, headers="keys", tablefmt="grid", showindex=False)
                if include_plot_export:
                    response += "\n\n" + export_csv_and_plot(df)
                return response

            # No rows to fetch -> commit for DML/DDL
            conn.commit()
            return "✅ SQL executed successfully."
    except Exception as e:
        return f"❌ SQL Error: {e}"


def get_db_schema() -> str:
    """Return a concise schema description to reduce LLM hallucination."""
    try:
        with sqlite3.connect("users.db") as conn:
            cur = conn.cursor()
            cur.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
            rows = cur.fetchall()
            if not rows:
                return "(no tables)"
            # Keep only CREATE TABLE lines
            defs = []
            for name, create_sql in rows:
                if create_sql:
                    defs.append(create_sql)
            return "\n".join(defs)
    except Exception:
        return "(schema unavailable)"


def sql_references_known_tables(sql: str) -> bool:
    try:
        with sqlite3.connect("users.db") as conn:
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
            tables = [row[0].lower() for row in cur.fetchall()]
        lowered = sql.lower()
        return any(t in lowered for t in tables) if tables else False
    except Exception:
        return True  # If we can't check, don't block

MODE_SQL = "SQL"
MODE_NL_SQL = "NL_SQL"
MODE_CHAT = "CHAT"


def classify_input(text: str) -> str:
    """Deterministic hints + LLM fallback."""
    t = text.strip()
    # quick deterministic check
    if re.match(r"^(SELECT|WITH|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|REPLACE|VACUUM|PRAGMA)\b", t, re.IGNORECASE):
        return MODE_SQL
    # LLM classification
    prompt = f"""
    Classify the input:
    - SQL: raw SQL command
    - NL_SQL: natural language request for SQL
    - CHAT: general question/chat
    Input: {t}
    Only reply: SQL, NL_SQL, CHAT
    """
    ans = ask_llm(prompt).upper()
    if ans in {MODE_SQL, MODE_NL_SQL, MODE_CHAT}:
        return ans
    return MODE_CHAT

def translate_to_sql(nl: str) -> str:
    schema = get_db_schema()
    prompt = f"""
    You are translating natural language to **SQLite** SQL.
    - Use only the provided schema.
    - If something cannot be answered with the schema, return an error comment beginning with `-- ERROR:` and explain briefly.
    - Output ONLY the SQL (no markdown fences, no prose) unless you're returning an `-- ERROR:` comment.

    SCHEMA:\n{schema}

    Instruction: {nl}
    """
    sql = ask_llm(prompt)
    if sql.startswith("ERROR"):
        return f"-- ERROR: {sql}"
    return sql.replace("```sql", "").replace("```", "").strip()

def finalize(state: AgentState, response: str, pending_sql: Optional[str] = None) -> AgentState:
    new_mem = (state["input"], response)
    mem = list(state.get("memory", []))
    mem.append(new_mem)
    return {
        **state,
        "memory": mem,
        "response": response,
        "pending_sql": pending_sql,
    }


def handle_chat(state: AgentState) -> AgentState:
    history = "\n".join([f"User: {q}\nBot: {a}" for q, a in state.get("memory", [])[-3:]])
    prompt = f"{history}\nUser: {state['input']}\nBot:"
    reply = ask_llm(prompt)
    if reply.startswith("ERROR"):
        reply = f"❌ {reply}"
    return finalize(state, reply)


def handle_confirm_or_cancel(state: AgentState) -> AgentState:
    text = state["input"].strip().upper()
    if state.get("pending_sql"):
        if text == "YES":
            sql = state["pending_sql"]
            result = run_sql_query(sql)
            return finalize(state, f"✅ SQL executed successfully.\n\n{result}", pending_sql=None)
        if text in {"NO", "CANCEL", "ABORT"}:
            return finalize(state, "✅ Cancelled pending query.", pending_sql=None)
        return finalize(state, "❌ Confirmation failed. Type YES to run, or CANCEL to abort.", pending_sql=state["pending_sql"])
    return state


def handle_sql(state: AgentState) -> AgentState:
    sql = state["input"].strip()

    # Require confirmation for dangerous queries
    if is_dangerous_sql(sql):
        msg = f"⚠️ Potentially dangerous SQL:\n```sql\n{sql}\n```\n❓ Type YES to confirm or CANCEL to abort."
        return finalize(state, msg, pending_sql=sql)

    include_plot = wants_plot_or_export(sql)
    result = run_sql_query(sql, include_plot)
    return finalize(state, result)


def handle_nl_sql(state: AgentState) -> AgentState:
    include_plot = wants_plot_or_export(state["input"])  # user intent flag

    sql = translate_to_sql(state["input"])
    if sql.startswith("-- ERROR:"):
        return finalize(state, f"❌ {sql}")

    if not sql_references_known_tables(sql):
        return finalize(state, "❌ The generated SQL references unknown tables/columns for this database.")

    if is_dangerous_sql(sql):
        msg = f"⚠️ Potentially dangerous SQL:\n```sql\n{sql}\n```\n❓ Type YES to confirm or CANCEL to abort."
        return finalize(state, msg, pending_sql=sql)

    result = run_sql_query(sql, include_plot)
    wrapped = f"🔍 Interpreted SQL:\n```sql\n{sql}\n```\n\n{result}"
    return finalize(state, wrapped)

def auto_handler(state: AgentState) -> AgentState:
    # Handle confirmation/cancel flow first
    if state.get("pending_sql"):
        return handle_confirm_or_cancel(state)

    mode = classify_input(state["input"])  # SQL | NL_SQL | CHAT

    if mode == MODE_SQL:
        return handle_sql(state)
    elif mode == MODE_NL_SQL:
        return handle_nl_sql(state)
    else:
        return handle_chat(state)

sg = StateGraph(AgentState)
sg.add_node("auto", RunnableLambda(auto_handler))
sg.set_entry_point("auto")
sg.set_finish_point("auto")
graph = sg.compile()

if __name__ == "__main__":
    conversation_memory: List[Tuple[str, str]] = []
    print("🤖 Ollama Agent (phi3) is ready. Type 'exit' to quit.")
    while True:
        user = input(">>> ")
        if user.strip().lower() == "exit":
            break
        result = graph.invoke({
            "input": user,
            "memory": conversation_memory,
            "response": "",
            "awaiting_confirmation": None,
            "pending_sql": None
        })
        # In this updated version, handlers already push to memory via finalize; we trust result["memory"].
        conversation_memory = result.get("memory", [])
        print(result["response"])
