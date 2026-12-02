"""Recommendation engine + impact calculator.
All numbers are ASSUMPTIONS. Replace co2_per_kg with values from openLCA Nexus
'EcoProfiles Recycled Plastics' (CC BY 4.0) or papers, and cite them."""
PRODUCTS = {
    "PET":  [{"product": "Polyester fabric / clothing", "co2_per_kg": 3.0, "cost_per_kg": 60},
             {"product": "3D printing filament", "co2_per_kg": 2.5, "cost_per_kg": 90}],
    "HDPE": [{"product": "Paving tiles (40:60 plastic:sand)", "co2_per_kg": 2.0, "cost_per_kg": 25,
              "plastic_kg_per_unit": 0.35, "unit": "tile"},
             {"product": "Plastic lumber (benches, decking)", "co2_per_kg": 1.8, "cost_per_kg": 40}],
    "LDPE": [{"product": "Plastic-sand bricks", "co2_per_kg": 1.6, "cost_per_kg": 20,
              "plastic_kg_per_unit": 0.5, "unit": "brick"},
             {"product": "Road bitumen additive", "co2_per_kg": 1.5, "cost_per_kg": 10}],
    "PP":   [{"product": "Bricks / furniture parts", "co2_per_kg": 1.9, "cost_per_kg": 30,
              "plastic_kg_per_unit": 0.5, "unit": "brick"}],
    "PS":   [{"product": "Insulation boards / concrete additive", "co2_per_kg": 1.2, "cost_per_kg": 35}],
    "PVC":  [],
}
AVG_ITEM_KG = {"PET": 0.025, "HDPE": 0.04, "LDPE": 0.01, "PP": 0.015, "PS": 0.01, "PVC": 0.05}


def recommend(plastic_type: str, total_kg: float = 0.0) -> dict:
    if plastic_type == "PVC":
        return {"type": "PVC", "warning": "Do NOT melt (toxic fumes). Send to safe disposal.", "options": []}
    out = []
    for o in sorted(PRODUCTS.get(plastic_type, []), key=lambda o: o["co2_per_kg"], reverse=True):
        item = {"product": o["product"], "co2_saved_kg": round(o["co2_per_kg"] * total_kg, 2),
                "est_cost": round(o["cost_per_kg"] * total_kg, 2)}
        if "plastic_kg_per_unit" in o:
            item["units_possible"] = int(total_kg // o["plastic_kg_per_unit"]); item["unit"] = o["unit"]
        out.append(item)
    return {"type": plastic_type, "total_kg": round(total_kg, 2), "best": out[0] if out else None, "options": out}


if __name__ == "__main__":
    import json
    print(json.dumps(recommend("HDPE", 4.2), indent=2))
