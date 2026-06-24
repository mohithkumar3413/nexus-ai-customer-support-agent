import sqlite3

DB_NAME = "support.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS customers (
        customer_id TEXT PRIMARY KEY,
        name TEXT,
        email TEXT,
        plan TEXT
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS orders (
        order_id TEXT PRIMARY KEY,
        customer_id TEXT,
        item TEXT,
        amount REAL,
        status TEXT
    )
    """)

    cur.execute("SELECT COUNT(*) FROM customers")
    if cur.fetchone()[0] == 0:
        customers = [
            ("CUST001", "Priya Sharma", "priya@example.com", "Pro"),
            ("CUST002", "Alex Chen", "alex@example.com", "Free"),
            ("CUST003", "Maria Gomez", "maria@example.com", "Enterprise"),
        ]

        orders = [
            ("ORD1001", "CUST001", "Annual Subscription", 199.0, "Active"),
            ("ORD1002", "CUST002", "Starter Pack", 0.0, "Active"),
            ("ORD1003", "CUST003", "Enterprise License", 4999.0, "Active"),
        ]

        cur.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)
        cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)

    conn.commit()
    conn.close()


def lookup_customer(customer_id):
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.execute(
        "SELECT customer_id, name, email, plan FROM customers WHERE customer_id=?",
        (customer_id,)
    )

    row = cur.fetchone()
    conn.close()

    if not row:
        return None

    return {
        "customer_id": row[0],
        "name": row[1],
        "email": row[2],
        "plan": row[3]
    }