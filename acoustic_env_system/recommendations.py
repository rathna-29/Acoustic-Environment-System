"""
recommendations.py
-------------------
Rule-based recommendation engine. Maps current noise level + detected
sound category to actionable suggestions for the user.
"""

CATEGORY_TIPS = {
    "traffic": "Traffic noise detected — close windows facing the road, or move to a room away from the street.",
    "construction": "Construction noise detected — consider noise-cancelling headphones or relocating temporarily.",
    "generator": "Generator hum detected — a low steady hum is often best masked with white noise or ANC headphones.",
    "dog_barking": "Dog barking detected — usually short-lived; a brief pause in focus work may be enough.",
    "siren": "Siren detected — typically brief; no action usually needed unless it persists.",
    "loud_music": "Loud music detected — consider closing windows/doors or using headphones with active noise cancellation.",
    "conversation": "Nearby conversation detected — consider a quieter room or noise-cancelling headphones for calls.",
}


def get_recommendations(noise_level_db: float, sound_category: str, predictions=None):
    recs = []

    if noise_level_db < 45:
        recs.append("Environment is quiet — good time for deep focus work or calls.")
    elif noise_level_db < 60:
        recs.append("Moderate noise level — manageable for most tasks; consider headphones for calls.")
    elif noise_level_db < 75:
        recs.append("Elevated noise level — use noise-cancelling headphones to stay focused.")
    else:
        recs.append("High noise level — strongly consider closing windows or moving to a quieter workspace.")

    if sound_category in CATEGORY_TIPS:
        recs.append(CATEGORY_TIPS[sound_category])

    if predictions:
        quiet_hours = [p for p in predictions if p["predicted_db"] < 50]
        loud_hours = [p for p in predictions if p["predicted_db"] >= 65]
        if loud_hours:
            times = ", ".join(p["target_time"] for p in loud_hours[:3])
            recs.append(f"Noise is predicted to rise around {times} — schedule important meetings outside this window.")
        if quiet_hours:
            times = ", ".join(p["target_time"] for p in quiet_hours[:3])
            recs.append(f"Quieter periods predicted around {times} — good windows for focus work.")

    return recs
