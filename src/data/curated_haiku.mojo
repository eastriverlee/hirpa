"""Curated public-domain Japanese haiku bank.

Per architecture.md §5.3 ("합성 금지 구역"), poetry and literary quotes
must come from real sources — never synthesized. This module carries a
small curated set of haikus by three canonical Edo-period masters:

- **松尾芭蕉 (Matsuo Bashō)**, 1644–1694
- **小林一茶 (Kobayashi Issa)**, 1763–1828
- **与謝蕪村 (Yosa Buson)**, 1716–1783

All three are firmly in the public domain. The texts carry a mix of
kanji and kana, which means mora counting cannot be derived from
`count_japanese_morae` alone (that function only sees kana). Each
haiku therefore ships with two companion annotations per line:

- **Furigana** — the fully-kana reading of that line. This lets the
  mora counter verify the numeric annotation and doubles as training
  data for the kanji→pronunciation mapping (a genuine char-level
  task the model must learn).
- **Mora count** — the pre-annotated count verified against canonical
  scholarship. With furigana available, `count_japanese_morae` over
  the furigana string is a cross-check rather than a source of truth.

Most entries follow the traditional 5-7-5 pattern; one famous Issa
poem (雀の子...) is included as a **jiamari** (extra-syllable)
5-8-7 example so the pattern-extraction task has answer diversity.
"""


struct CuratedHaiku(Copyable, Movable):
    var full_text: String
    var line1: String
    var line2: String
    var line3: String
    var line1_furigana: String
    var line2_furigana: String
    var line3_furigana: String
    var line1_morae: Int
    var line2_morae: Int
    var line3_morae: Int
    var author: String

    fn __init__(
        out self,
        var full_text: String,
        var line1: String,
        var line2: String,
        var line3: String,
        var line1_furigana: String,
        var line2_furigana: String,
        var line3_furigana: String,
        line1_morae: Int,
        line2_morae: Int,
        line3_morae: Int,
        var author: String,
    ):
        self.full_text = full_text^
        self.line1 = line1^
        self.line2 = line2^
        self.line3 = line3^
        self.line1_furigana = line1_furigana^
        self.line2_furigana = line2_furigana^
        self.line3_furigana = line3_furigana^
        self.line1_morae = line1_morae
        self.line2_morae = line2_morae
        self.line3_morae = line3_morae
        self.author = author^

    fn __moveinit__(out self, deinit take: Self):
        self.full_text = take.full_text^
        self.line1 = take.line1^
        self.line2 = take.line2^
        self.line3 = take.line3^
        self.line1_furigana = take.line1_furigana^
        self.line2_furigana = take.line2_furigana^
        self.line3_furigana = take.line3_furigana^
        self.line1_morae = take.line1_morae
        self.line2_morae = take.line2_morae
        self.line3_morae = take.line3_morae
        self.author = take.author^

    fn __copyinit__(out self, read copy: Self):
        self.full_text = String(copy.full_text)
        self.line1 = String(copy.line1)
        self.line2 = String(copy.line2)
        self.line3 = String(copy.line3)
        self.line1_furigana = String(copy.line1_furigana)
        self.line2_furigana = String(copy.line2_furigana)
        self.line3_furigana = String(copy.line3_furigana)
        self.line1_morae = copy.line1_morae
        self.line2_morae = copy.line2_morae
        self.line3_morae = copy.line3_morae
        self.author = String(copy.author)

    fn full_furigana(self) -> String:
        return (
            String(self.line1_furigana) + String("\n")
            + String(self.line2_furigana) + String("\n")
            + String(self.line3_furigana)
        )

    fn is_traditional_five_seven_five(self) -> Bool:
        return (
            self.line1_morae == 5
            and self.line2_morae == 7
            and self.line3_morae == 5
        )


fn default_public_domain_haiku_bank() -> List[CuratedHaiku]:
    var bank = List[CuratedHaiku]()

    bank.append(CuratedHaiku(
        String("古池や\n蛙飛び込む\n水の音"),
        String("古池や"),
        String("蛙飛び込む"),
        String("水の音"),
        String("ふるいけや"),
        String("かわずとびこむ"),
        String("みずのおと"),
        5, 7, 5,
        String("松尾芭蕉"),
    ))
    bank.append(CuratedHaiku(
        String("夏草や\n兵どもが\n夢の跡"),
        String("夏草や"),
        String("兵どもが"),
        String("夢の跡"),
        String("なつくさや"),
        String("つわものどもが"),
        String("ゆめのあと"),
        5, 7, 5,
        String("松尾芭蕉"),
    ))
    bank.append(CuratedHaiku(
        String("閑さや\n岩にしみ入る\n蝉の声"),
        String("閑さや"),
        String("岩にしみ入る"),
        String("蝉の声"),
        String("しずかさや"),
        String("いわにしみいる"),
        String("せみのこえ"),
        5, 7, 5,
        String("松尾芭蕉"),
    ))
    bank.append(CuratedHaiku(
        String("雲の峰\nいくつ崩れて\n月の山"),
        String("雲の峰"),
        String("いくつ崩れて"),
        String("月の山"),
        String("くものみね"),
        String("いくつくずれて"),
        String("つきのやま"),
        5, 7, 5,
        String("松尾芭蕉"),
    ))
    bank.append(CuratedHaiku(
        String("よく見れば\n薺花咲く\n垣根かな"),
        String("よく見れば"),
        String("薺花咲く"),
        String("垣根かな"),
        String("よくみれば"),
        String("なずなはなさく"),
        String("かきねかな"),
        5, 7, 5,
        String("松尾芭蕉"),
    ))

    bank.append(CuratedHaiku(
        String("雀の子\nそこのけそこのけ\nお馬が通る"),
        String("雀の子"),
        String("そこのけそこのけ"),
        String("お馬が通る"),
        String("すずめのこ"),
        String("そこのけそこのけ"),
        String("おうまがとおる"),
        5, 8, 7,
        String("小林一茶"),
    ))
    bank.append(CuratedHaiku(
        String("我と来て\n遊べや親の\nない雀"),
        String("我と来て"),
        String("遊べや親の"),
        String("ない雀"),
        String("われときて"),
        String("あそべやおやの"),
        String("ないすずめ"),
        5, 7, 5,
        String("小林一茶"),
    ))
    bank.append(CuratedHaiku(
        String("やせ蛙\n負けるな一茶\nこれにあり"),
        String("やせ蛙"),
        String("負けるな一茶"),
        String("これにあり"),
        String("やせがえる"),
        String("まけるないっさ"),
        String("これにあり"),
        5, 7, 5,
        String("小林一茶"),
    ))

    bank.append(CuratedHaiku(
        String("菜の花や\n月は東に\n日は西に"),
        String("菜の花や"),
        String("月は東に"),
        String("日は西に"),
        String("なのはなや"),
        String("つきはひがしに"),
        String("ひはにしに"),
        5, 7, 5,
        String("与謝蕪村"),
    ))
    bank.append(CuratedHaiku(
        String("春の海\nひねもすのたり\nのたりかな"),
        String("春の海"),
        String("ひねもすのたり"),
        String("のたりかな"),
        String("はるのうみ"),
        String("ひねもすのたり"),
        String("のたりかな"),
        5, 7, 5,
        String("与謝蕪村"),
    ))

    return bank^
