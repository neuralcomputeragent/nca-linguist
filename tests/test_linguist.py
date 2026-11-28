"""The linguist's experts on small made-up languages, and their place in the kernel."""
from __future__ import annotations

import pytest
from nca.kernel import Kernel
from nca.objects import Store
from nca.packages import discover, install

from nca_linguist import FormOf, NumberSystem, WordsToGaps, forms, matching, numerals, pairing
from nca_linguist.tables import gap, rows

COUNTING = "pa\t1\nti\t2\nko\t3\nsu\t4\nmun ti\t7\nti mun pa\t11\nko mun\t15\nsu mun ko\t23\n"
PLURALS = ("one\tmany\nlap\tlapta\nsik\tsikta\nmub\tmubda\nrog\trogda\ntes\ttesta\nnuz\tnuzda\nfot\tfotta\nvid\tvidda\n"
           "kip\t__(a)__\ndag\t__(b)__\n")


def test_rows_are_cut_at_tabs_bars_and_runs_of_spaces_and_gaps_are_named() -> None:
    assert rows("a\tb\n\nc | d\ne    f") == [["a", "b"], ["c", "d"], ["e", "f"]]
    assert [gap(cell) for cell in ("__(3a)__", "(b)", "word", "(a long aside)")] == ["3a", "b", None, None]


def test_the_values_of_numeral_morphs_are_found_and_numbers_read_and_written() -> None:
    found = numerals.system(COUNTING, [])
    assert found is not None and {name: found.value[name][1] for name in ("pa", "ti", "ko", "su", "mun")} == {"pa": 1, "ti": 2, "ko": 3, "su": 4, "mun": 5}
    assert numerals.solve(COUNTING, "", ["ko mun ti", "13", "20"]) == ["17", "ti mun ko", "su mun"]


def test_equations_of_numerals_are_solved_without_any_value_given() -> None:
    data = "pa + pa = ti\nti + pa = ko\nti × ti = su\nsu + pa = mun\nmun + ti = mun ti\nti × mun + pa = ti mun pa\n"
    assert numerals.solve(data, "", ["ko + su = mun ti", "ko mun pa"]) == ["3 + 4 = 7", "16"]


def test_numerals_given_with_their_values_out_of_order_are_matched() -> None:
    data = "The numerals, in no order:\n\nti mun\nko\nmun pa\npa\nti mun ko\nmun\n\n1\t3\t5\t6\t10\t13\n"
    assert numerals.solve(data, "", ["ti mun", "mun pa", "ko mun"]) == ["10", "6", "15"]


def test_a_form_is_made_by_the_change_its_neighbouring_sound_decides() -> None:
    assert forms.solve(PLURALS, "Fill in the gaps.", ["__(a)__", "(b)"]) == ["kipta", "dagda"]
    assert forms.solve(PLURALS, "Give the form for many.", ["nep ‘stone’", "zog"]) == ["nepta", "zogda"]


MANY = [("lam", "lamti"), ("sak", "sakti"), ("ran", "ranti"), ("salk", "salkti"), ("pala", "palani"), ("mada", "madani"),
        ("tara", "tarani"), ("bon", "bontu"), ("kol", "koltu"), ("dos", "dostu"), ("molk", "molktu"), ("ronk", "ronktu")]


def test_an_ending_is_made_of_parts_and_a_joining_no_row_shows_is_made() -> None:
    """The ending's consonant goes by the last sound and its vowel by the last vowel, wherever that stands; no row
    ends in ``o``. Whole endings learned as such give one of the three seen."""
    apart, whole = forms.Parts(MANY), forms.Edges(MANY)
    assert apart.parts is not None
    assert [apart.made(word)[0] for word in ("pako", "sano", "danka", "lork")] == ["pakonu", "sanonu", "dankani", "lorktu"]
    assert whole.made("pako")[0] in ("pakoni", "pakotu") and whole.made("danka")[0] == "dankani"


def test_endings_with_nothing_in_common_are_kept_whole() -> None:
    pairs = [("lam", "lamti"), ("sak", "sakti"), ("pala", "palako"), ("mada", "madako"), ("bon", "bonsu"), ("kol", "kolsu"),
             ("pako", "pakone"), ("sano", "sanone"), ("ran", "ranti"), ("tara", "tarako"), ("dos", "dossu"), ("lapo", "lapone")]
    apart = forms.Parts(pairs)
    assert apart.parts is None
    assert [apart.made(word) for word in ("nak", "nako", "naka", "nok")] == [forms.Edges(pairs).made(word) for word in ("nak", "nako", "naka", "nok")]


def test_a_change_inside_the_word_is_learned_sound_by_sound() -> None:
    pairs = [("tuna", "tona"), ("lupa", "lopa"), ("sita", "sita"), ("muki", "moki"), ("pali", "pali"), ("runo", "rono"), ("teku", "teko")]
    assert forms.Forms(pairs).made("kuma") == ("koma", (1, 35))


def test_listed_words_go_to_the_gaps_they_are_most_like() -> None:
    data = "meaning\tnorth\tsouth\nfire\ttalu\tdalo\nstone\tkiri\t(a)\nwater\t(b)\tbemo\nbird\tsuka\tzugo\nmoon\t(c)\tlano\n"
    assert matching.solve(data, "The missing words are:\ngiro, lanu, pemu", ["(a)", "(b)", "(c)"]) == ["giro", "pemu", "lanu"]
    assert matching.likeness("talu", "dalo") > matching.likeness("talu", "bemo")


def test_two_lists_are_found_and_paired_where_the_phrases_and_translations_share_alike() -> None:
    data = ("1. tama sul\n2. tama rek\n3. noli sul\n4. noli rek\n5. tama\n6. sul\n\n"
            "A. small bird\nB. red house\nC. red\nD. small house\nE. red bird\nF. house\n")
    assert [[label for label, _ in one] for one in pairing.lists(data)] == [list("123456"), list("ABCDEF")]
    found = pairing.solve(data, "Match them.", ["1.", "2.", "3.", "4.", "5.", "6."])
    assert sorted(found) == list("ABCDEF") and pairing.solve(data, "Match them.", ["1."]) == found[:1]


def test_forms_of_two_words_are_forms() -> None:
    data = "mi lapa\tlapin\nmi suko\tsukon\nmi tera\tterin\nmi povo\tpovon\nmi kela\t(a)\n"
    assert forms.solve(data, "Fill the gap.", ["(a)"]) == ["kelin"]


def test_an_expert_leaves_what_it_cannot_answer() -> None:
    assert NumberSystem().invoke(COUNTING, "", ("ti mun", "not a numeral")) == ("10", "")
    with pytest.raises(LookupError):
        FormOf().invoke("no table here", "", ("word",))
    with pytest.raises(LookupError):
        WordsToGaps().invoke(PLURALS, "no list", ("(a)",))


def test_the_package_contributes_to_the_kernel() -> None:
    store = Store()
    assert Kernel(install(store, discover(store).resolve("nca.linguist"))) is not None
