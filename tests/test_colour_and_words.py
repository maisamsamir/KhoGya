"""Colour check, rare-word weighting and the stronger place penalty."""
from app import config
from app.ai import colour
from app.ai.features import breakdown, combine, keyword_overlap


def _pair(**kw):
    f = dict(text_sim=0.8, keyword_overlap=0.6, image_sim=0.0, has_image_pair=0.0, cross_sim=0.28, has_cross=1.0,
             place_dist_m=0.0, place_known=1.0, same_zone=1.0, time_gap_h=0.0, lost_window_h=3.0, early_h=0.0)
    f.update(kw)
    return f


def test_colour_words():
    assert colour.colours_in("Navy blue backpack") == {"blue"}
    assert colour.colours_in("dark-green Crofton bottle") == {"green"}
    assert colour.colours_in("black and white earbuds") == {"black", "white"}
    assert colour.colours_in("Casio fx-991ES calculator") == set()


def test_similar_colours_lose_little_and_different_ones_a_lot():
    assert colour.text_fit({"grey"}, {"grey"}) == 1.0  # grey and silver are one colour
    assert colour.text_fit({"red"}, {"pink"}) == config.COLOUR_CLOSE_FIT
    assert colour.text_fit({"green"}, {"black"}) == 0.0
    assert colour.text_fit({"red"}, {"blue"}) == 0.0
    same = combine(0.8, _pair(colour_fit=1.0))
    close = combine(0.8, _pair(colour_fit=config.COLOUR_CLOSE_FIT))
    different = combine(0.8, _pair(colour_fit=0.0))
    unknown = combine(0.8, _pair())
    assert same == unknown
    assert 0.85 * same <= close < same
    assert different <= same * (1 - config.COLOUR_WEIGHT) + 1e-9


def test_photo_colour_verdict():
    black_photo = {c: 0.02 for c in colour.PHOTO_COLOURS} | {"black": 0.8}
    assert colour._photo_verdict({"green"}, black_photo)[0] == 0.0
    assert colour._photo_verdict({"black"}, black_photo)[0] == 1.0
    assert colour._photo_verdict({"grey"}, black_photo)[0] == config.COLOUR_CLOSE_FIT
    unclear = {c: 1 / len(colour.PHOTO_COLOURS) for c in colour.PHOTO_COLOURS}
    assert colour._photo_verdict({"green"}, unclear)[0] is None


def test_colour_row_and_capped_photo_fit():
    rows = {r[0]: r for r in breakdown(_pair(cross_sim=0.30, colour_fit=0.0, colour_lost="green",
                                            colour_found="black", colour_from_photo=1.0))}
    assert rows["Colour"][1] == 0.0 and rows["Colour"][2] == "green vs black in the photo"
    assert rows["Photo fit"][1] <= 0.3  # the photo shows another colour, so it can't "fit" the words
    assert "Colour" not in {r[0] for r in breakdown(_pair())}


def test_brand_names_count_more_than_common_words():
    lost = "Water bottle. Crofton water bottle. Crofton company."
    assert keyword_overlap(lost, "Water bottle. Crofton bottle") > keyword_overlap(lost, "Water bottle. Steel bottle cap")
    assert keyword_overlap("Water bottle. water bottle", "Water bottle. waterbottle") > 0.5  # written together


def test_far_place_costs_more():
    here, near, far = (combine(0.8, _pair(place_dist_m=d)) for d in (0.0, 90.0, 310.0))
    assert here > near > far
    assert far <= here * 0.8  # ~300 m on campus is far
    assert near >= here * 0.85


def test_310_m_is_a_different_place():
    here, far = (combine(0.8, _pair(place_dist_m=d)) for d in (0.0, 310.0))
    assert far <= here * 0.65  # ~300 m on campus is a different place: at least a third off


def test_no_photo_from_owner_is_not_punished_hard():
    from app.ai import ranker
    no_photo = dict(text_sim=0.9, keyword_overlap=0.7, image_sim=0.0, has_image_pair=0.0, cross_sim=0.0, has_cross=0.0,
                    place_dist_m=0.0, place_known=1.0, same_zone=1.0, time_gap_h=1.0, lost_window_h=4.0)
    with_photo = {**no_photo, "image_sim": 0.85, "has_image_pair": 1.0, "cross_sim": 0.28, "has_cross": 1.0}
    a, b = ranker.score_many([no_photo, with_photo])
    assert a >= 0.75  # a near-identical description alone is a strong match
    assert a >= b - 0.15
