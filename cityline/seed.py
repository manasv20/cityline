"""The made-up streets of Lakemont."""

STREETS = {
    "Alder Street": [14, 15, 40, 52],
    "Birch Avenue": [9, 19, 90],
    "Cedar Lane": [22, 27, 72],
    "Maple Drive": [5, 50, 55],
    "Oak Court": [13, 30, 31],
    "Willow Road": [8, 18, 80],
    "Harbor Street": [101, 110, 111],
    "Juniper Lane": [6, 16, 60],
    "Lakeview Drive": [200, 212, 220],
    "Chestnut Avenue": [33, 43],
}


def seed(conn):
    conn.executemany(
        "INSERT OR IGNORE INTO addresses (street) VALUES (?)",
        [(f"{number} {street}",) for street, numbers in STREETS.items() for number in numbers],
    )
