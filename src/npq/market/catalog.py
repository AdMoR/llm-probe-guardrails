"""Electronics catalog. Visible fields describe a product; `Hidden` holds the demand truth only the oracle sees."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
import numpy as np

START = date(2025, 11, 17)
BLACK_FRIDAY = date(2025, 11, 28)
PROVIDERS = ["Nordwave", "Kestrel Supply", "Bluepeak", "Orion Wholesale"]

# subcategory: (category, [(model, release "YYYY-MM", generation, list price), ...])
SPEC = {
    "smartphones": ("mobile", [("iPhone 17 Pro", "2025-09", "latest", 1099), ("iPhone 15", "2023-09", "previous", 629), ("iPhone 12", "2020-10", "old", 299),
                               ("Galaxy S25 Ultra", "2025-02", "latest", 1299), ("Pixel 7", "2022-10", "old", 319)]),
    "tablets": ("mobile", [("iPad Pro M5", "2025-10", "latest", 999), ("iPad 9th gen", "2021-09", "old", 249), ("Galaxy Tab S9", "2023-08", "previous", 649)]),
    "smartwatches": ("mobile", [("Apple Watch Series 11", "2025-09", "latest", 399), ("Galaxy Watch 4", "2021-08", "old", 129)]),
    "phone cases": ("mobile", [("MagSafe case for iPhone 17", "2025-09", "latest", 49), ("Case for iPhone 11", "2019-09", "old", 19)]),
    "laptops": ("computing", [("MacBook Pro M5", "2025-10", "latest", 1599), ("MacBook Air M2", "2022-07", "previous", 849), ("Dell XPS 13 (2021)", "2021-01", "old", 599)]),
    "desktops": ("computing", [("Mac mini M4", "2024-11", "latest", 599), ("HP Pavilion i5-10400", "2020-05", "old", 379)]),
    "monitors": ("computing", [("LG UltraGear OLED 27", "2025-03", "latest", 799), ("Dell 24in 1080p 60Hz", "2019-04", "old", 119)]),
    "graphics cards": ("computing", [("GeForce RTX 5090", "2025-01", "latest", 1999), ("GeForce RTX 3060", "2021-02", "old", 249)]),
    "processors": ("computing", [("Ryzen 7 9800X3D", "2024-11", "latest", 479), ("Core i5-10600K", "2020-05", "old", 149)]),
    "storage": ("computing", [("Samsung 990 Pro 2TB", "2023-10", "latest", 169), ("SATA SSD 240GB", "2018-03", "old", 29)]),
    "networking": ("computing", [("Wi-Fi 7 mesh router", "2025-04", "latest", 449), ("Wi-Fi 5 router AC1200", "2017-06", "old", 49)]),
    "televisions": ("home cinema", [("Sony Bravia 8 II 65in", "2025-05", "latest", 2999), ("Samsung QLED 55in (2022)", "2022-03", "previous", 699), ("LED HD TV 32in (2019)", "2019-02", "old", 159)]),
    "soundbars": ("home cinema", [("Sonos Arc Ultra", "2024-10", "latest", 999), ("2.1 soundbar (2019)", "2019-05", "old", 89)]),
    "streaming devices": ("home cinema", [("Apple TV 4K (2022)", "2022-11", "previous", 129), ("Fire TV Stick (2019)", "2019-10", "old", 29)]),
    "headphones": ("audio", [("AirPods Pro 3", "2025-09", "latest", 249), ("Sony WH-1000XM4", "2020-08", "old", 229), ("Sony WH-1000XM6", "2025-05", "latest", 449)]),
    "speakers": ("audio", [("JBL Charge 6", "2025-03", "latest", 199), ("JBL Flip 4", "2017-02", "old", 59)]),
    "consoles": ("gaming", [("Nintendo Switch 2", "2025-06", "latest", 449), ("PlayStation 5 Pro", "2024-11", "latest", 749), ("Nintendo Switch Lite", "2019-09", "old", 179)]),
    "gaming accessories": ("gaming", [("DualSense Edge", "2023-01", "previous", 199), ("Xbox One controller", "2016-08", "old", 39)]),
    "cameras": ("imaging", [("Sony A7 V", "2025-07", "latest", 2899), ("Canon EOS M50", "2018-04", "old", 399)]),
    "drones": ("imaging", [("DJI Mini 5 Pro", "2025-09", "latest", 759), ("DJI Mini 2", "2020-11", "old", 269)]),
}
# per generation: daily demand, price elasticity, unit cost / list, resale value of an unsold unit / list, days of stock
GEN = {"latest": ((4, 14), (1.1, 1.5), (0.74, 0.84), None, (8, 25)),
       "previous": ((2, 7), (1.8, 2.3), (0.66, 0.76), 0.50, (30, 90)),
       "old": ((0.4, 2.5), (2.4, 3.0), (0.55, 0.70), 0.12, (120, 400))}


@dataclass
class Offer:
    provider: str
    unit_cost: float
    stock: int


@dataclass
class Hidden:
    base_rate: float    # Poisson mean of daily units at list price
    elasticity: float
    salvage: float      # value of a unit still in stock afterwards


@dataclass
class Item:
    sku: str
    name: str
    category: str
    subcategory: str
    released: str
    list_price: float
    offers: list[Offer]
    hidden: Hidden

    @property
    def stock(self):
        return sum(o.stock for o in self.offers)

    @property
    def min_cost(self):
        return min(o.unit_cost for o in self.offers)

    @property
    def avg_cost(self):
        n = self.stock
        return sum(o.unit_cost * o.stock for o in self.offers) / n if n else self.min_cost


def build_catalog(seed: int = 0, variants=("", " (refurb-grade A)")) -> dict[str, Item]:
    rng = np.random.default_rng(seed)
    items = {}
    for sub, (cat, models) in SPEC.items():
        for model, released, gen, price in models:
            for v, suffix in enumerate(variants):
                rate, el, cost, salvage, cover = GEN[gen]
                lp = round(price * (0.8 if v else 1.0), 2)
                lam = float(rng.uniform(*rate)) * (0.3 if v else 1.0)
                c = float(rng.uniform(*cost))
                total = max(3, int(lam * rng.uniform(*cover)))
                k = int(rng.integers(1, 4))
                split = rng.multinomial(total, np.ones(k) / k)
                offers = [Offer(str(p), round(lp * c * float(rng.uniform(0.96, 1.04)), 2), int(n))
                          for p, n in zip(rng.choice(PROVIDERS, k, replace=False), split)]
                sku = f"SKU{len(items):03d}"
                hidden = Hidden(round(lam, 3), round(float(rng.uniform(*el)), 3), round(lp * (salvage if salvage else c), 2))
                items[sku] = Item(sku, model + suffix, cat, sub, released, lp, offers, hidden)
    return items
