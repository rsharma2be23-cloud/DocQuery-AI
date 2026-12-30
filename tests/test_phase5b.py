from backend.services.evidence import compatible_question


def test_premise_mismatch():
    assert not compatible_question("Who was not selected?", "Alex was selected.")
    assert compatible_question("Who was not selected?", "Sam was not selected.")
    assert not compatible_question(
        "Which city lies on the west bank?", "Ada lies on the east bank."
    )
    assert compatible_question(
        "Which city lies on the west bank?", "Uta lies on the west bank."
    )
    assert compatible_question(
        "Compare east and west banks.", "Ada lies on the east bank."
    )
