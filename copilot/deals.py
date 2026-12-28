"""Made-up deals data. The same seed always gives the same table."""
import csv
import io
import random
from datetime import date, timedelta

COLUMNS = ["deal_id", "created", "closed", "region", "segment", "product", "amount_eur",
           "discount_pct", "stage"]


def make_deals(n: int = 240, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    deals = []
    for i in range(1, n + 1):
        created = date(2026, 1, 1) + timedelta(days=rng.randrange(270))
        segment = rng.choices(["SMB", "Mid-Market", "Enterprise"], [5, 4, 2])[0]
        product = rng.choice(["Insight", "Flow"])
        users = {"SMB": rng.randint(10, 60), "Mid-Market": rng.randint(50, 300),
                 "Enterprise": rng.randint(250, 1200)}[segment]
        discount = rng.choice([0, 0, 5, 10, 15, 20, 25])
        price = 40 if product == "Insight" else 65
        win_rate = {"SMB": 0.35, "Mid-Market": 0.45, "Enterprise": 0.25}[segment]
        stage = "open" if rng.random() < 0.2 else ("won" if rng.random() < win_rate else "lost")
        closed = "" if stage == "open" else str(created + timedelta(days=rng.randint(14, 120)))
        deals.append(dict(zip(COLUMNS, [
            f"D{i:03d}", str(created), closed, rng.choice(["France", "DACH", "UK", "Nordics"]),
            segment, product, round(users * price * 12 * (1 - discount / 100)), discount, stage])))
    return deals


def deals_csv() -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(make_deals())
    return out.getvalue()
