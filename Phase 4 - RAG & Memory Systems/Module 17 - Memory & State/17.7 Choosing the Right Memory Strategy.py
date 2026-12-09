def recommend_memory_strategy(
    expected_turns_per_session: int,
    sessions_per_user: int,
    needs_entity_tracking: bool,
    privacy_sensitive: bool,
) -> dict:
    """
    Decision helper for memory architecture.
    Returns recommended primary and optional secondary strategy.
    """
    recommendations = []

    if expected_turns_per_session <= 20:
        primary = "WindowMemory"
        reason = "Short sessions fit entirely in window; simplest approach."
    elif expected_turns_per_session <= 100:
        primary = "SummaryMemory"
        reason = "Medium sessions benefit from compression of older context."
    else:
        primary = "VectorMemory"
        reason = "Long sessions need semantic retrieval to avoid context overflow."

    recommendations.append({"strategy": primary, "reason": reason})

    if needs_entity_tracking:
        recommendations.append(
            {
                "strategy": "EntityMemory (add-on)",
                "reason": "Extract and track structured facts about people, products, and concepts.",
            }
        )

    if sessions_per_user > 1:
        recommendations.append(
            {
                "strategy": "PersistentSession (SQLite or PostgreSQL)",
                "reason": "Cross-session persistence required for returning users.",
            }
        )

    if privacy_sensitive:
        recommendations.append(
            {
                "note": "Use local storage only (SQLite, local ChromaDB). Avoid sending history to hosted vector DBs."
            }
        )

    return {
        "primary": primary,
        "all_strategies": recommendations,
        "session_turns": expected_turns_per_session,
        "multi_session": sessions_per_user > 1,
    }


if __name__ == "__main__":
    examples = [
        (8, 1, False, False),   # simple chatbot
        (50, 5, True, False),   # customer support
        (500, 20, True, True),  # personal assistant, privacy-sensitive
    ]
    for turns, sessions, entities, private in examples:
        rec = recommend_memory_strategy(turns, sessions, entities, private)
        print(f"Turns={turns}, Sessions={sessions}, Entities={entities}, Private={private}")
        print(f"  -> Primary: {rec['primary']}")
        for s in rec["all_strategies"]:
            if "strategy" in s:
                print(f"     + {s['strategy']}: {s['reason']}")
            elif "note" in s:
                print(f"     ! Note: {s['note']}")
        print()
