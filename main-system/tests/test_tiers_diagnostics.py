from clas import languages as L
from clas_steer import diagnostics as D
from clas_steer.tiers import h_spare_pairs, s_pairs


def test_official_pair_counts():
    assert len(L.pairs("t1")) == 90
    assert len(L.pairs("t2")) == 100
    assert all(len(L.pairs("t3", t)) == 19 for t in L.T3_TARGETS)
    assert len(L.pairs("bonus")) == 100


def test_s_pairs_stratified():
    for track, targets in (("t1", L.HIGH), ("t2", L.LOW)):
        ps = s_pairs(track)
        assert sorted(t for _, t in ps) == sorted(targets)
        assert all(s != t for s, t in ps) and set(ps) <= set(L.pairs(track))
    for t in L.T3_TARGETS:
        ps = s_pairs("t3", t)
        assert len(ps) == 6 and set(ps) <= set(L.pairs("t3", t))
    assert set(s_pairs("bonus")) <= set(L.pairs("bonus"))


def test_spares():
    assert sorted({t for _, t in h_spare_pairs()}) == ["it", "ka", "sk"]


def test_fail_type():
    m = L.flores_to_code()
    assert D.fail_type("ru", "rus_Cyrl", "en", "ru", m) == "hit"
    assert D.fail_type("bul_Cyrl", "bul_Cyrl", "en", "ru", m) == "lookalike"
    assert D.fail_type("prs_Arab", "prs_Arab", "en", "fa", m) == "lookalike"
    assert D.fail_type("dan_Latn", "dan_Latn", "de", "no", m) == "lookalike"
    assert D.fail_type("en", "eng_Latn", "de", "no", m) == "english"
    assert D.fail_type("de", "deu_Latn", "de", "no", m) == "source"
    assert D.fail_type("unk", "war_Latn", "en", "ru", m) == "unsure"
    assert D.fail_type("unk", "yue_Hant", "en", "zh", m) == "unsure_tgt"
    assert D.fail_type("unk", "nob_Latn", "en", "no", m) == "unsure_tgt"
    assert D.fail_type("ja", "jpn_Jpan", "en", "ru", m) == "other"


def test_letter_shares_and_fa_orthography():
    s = D.letter_shares("Python 是一种编程语言")
    assert s["latin_share"] == round(6 / 13, 3) and s["cjk_share"] == round(7 / 13, 3)
    assert D.letter_shares("日本語のテキスト")["cjk_share"] == 1.0
    o = D.fa_orthography("\u0645\u06cc\u200c\u062a\u0648\u0627\u0646\u0645 \u0645\u06cc \u062a\u0648\u0627\u0646\u0645 \u064a")
    assert o == {"zwnj": 1, "mi_space": 1, "arabic_yk": 1}


def test_loop_detector():
    assert D.is_loop("The answer is yes. " * 40)
    normal = ("Climate change is driven mainly by greenhouse gas emissions from burning coal, oil and gas, "
              "by deforestation that removes carbon sinks, and by agriculture, which releases methane and "
              "nitrous oxide. Industrial processes such as cement production add further carbon dioxide.")
    assert not D.is_loop(normal)
    assert not D.is_loop("short")
    # multi-byte scripts must not look loopy (the old zlib rule flagged normal Hindi/Thai text)
    hindi = ("जलवायु परिवर्तन मुख्य रूप से कोयला, तेल और गैस जलाने से होने वाले ग्रीनहाउस गैस उत्सर्जन, "
             "वनों की कटाई और कृषि के कारण होता है। सीमेंट उत्पादन जैसी औद्योगिक प्रक्रियाएँ भी कार्बन "
             "डाइऑक्साइड बढ़ाती हैं, जबकि महासागर और जंगल इसका कुछ हिस्सा सोख लेते हैं।")
    assert not D.is_loop(hindi)
    assert D.is_loop("kwa kuzingatia mawazo ya kawaida, na " * 30)
