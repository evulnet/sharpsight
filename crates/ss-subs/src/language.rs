//! Language tags, so "eng", "en", "English" and "en-US" all match a preferred language of
//! English. Containers use ISO 639-2 (Matroska: "eng", "fre" or "fra"), file names use
//! anything, and settings use ISO 639-1 where there is one.

use std::fmt;

/// A language: its ISO 639-1 code where it has one (otherwise ISO 639-2/T, or 639-3 for a
/// few such as Cantonese), and optionally a region or script ("BR", "419", "Hans").
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LangCode {
    pub code: &'static str,
    pub region: Option<String>,
}

impl LangCode {
    /// The language's English name, with its region if any: "Portuguese (Brazil)".
    pub fn display_name(&self) -> String {
        let name = entry(self.code).map(|e| e.names[0]).unwrap_or(self.code);
        match &self.region {
            Some(r) => format!("{name} ({})", region_name(r).map(str::to_owned).unwrap_or_else(|| r.clone())),
            None => name.to_owned(),
        }
    }

    /// The same language, ignoring regions unless both have one: en-US matches en, but not en-GB.
    pub fn matches(&self, other: &LangCode) -> bool {
        self.code == other.code
            && match (&self.region, &other.region) {
                (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
                _ => true,
            }
    }

    /// The ISO 639-2 code (bibliographic, as Matroska uses), such as "fre" for French.
    pub fn iso639_2(&self) -> &'static str {
        entry(self.code).map(|e| if e.b.is_empty() { e.t } else { e.b }).unwrap_or(self.code)
    }
}

impl fmt::Display for LangCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.region {
            Some(r) => write!(f, "{}-{r}", self.code),
            None => f.write_str(self.code),
        }
    }
}

struct Entry {
    /// ISO 639-1 ("" if none).
    one: &'static str,
    /// ISO 639-2/T (or 639-3).
    t: &'static str,
    /// ISO 639-2/B where it differs from /T.
    b: &'static str,
    /// English names, the usual one first, then other names it goes by.
    names: &'static [&'static str],
}

const fn e(one: &'static str, t: &'static str, b: &'static str, names: &'static [&'static str]) -> Entry {
    Entry { one, t, b, names }
}

const TABLE: &[Entry] = &[
    e("af", "afr", "", &["Afrikaans"]),
    e("sq", "sqi", "alb", &["Albanian"]),
    e("am", "amh", "", &["Amharic"]),
    e("ar", "ara", "", &["Arabic"]),
    e("hy", "hye", "arm", &["Armenian"]),
    e("az", "aze", "", &["Azerbaijani"]),
    e("eu", "eus", "baq", &["Basque"]),
    e("be", "bel", "", &["Belarusian"]),
    e("bn", "ben", "", &["Bengali", "Bangla"]),
    e("bs", "bos", "", &["Bosnian"]),
    e("bg", "bul", "", &["Bulgarian"]),
    e("my", "mya", "bur", &["Burmese"]),
    e("ca", "cat", "", &["Catalan"]),
    e("zh", "zho", "chi", &["Chinese", "Mandarin"]),
    e("", "yue", "", &["Cantonese"]),
    e("hr", "hrv", "", &["Croatian"]),
    e("cs", "ces", "cze", &["Czech"]),
    e("da", "dan", "", &["Danish"]),
    e("nl", "nld", "dut", &["Dutch", "Flemish"]),
    e("en", "eng", "", &["English"]),
    e("eo", "epo", "", &["Esperanto"]),
    e("et", "est", "", &["Estonian"]),
    e("", "fil", "", &["Filipino"]),
    e("tl", "tgl", "", &["Tagalog"]),
    e("fi", "fin", "", &["Finnish"]),
    e("fr", "fra", "fre", &["French"]),
    e("gl", "glg", "", &["Galician"]),
    e("ka", "kat", "geo", &["Georgian"]),
    e("de", "deu", "ger", &["German"]),
    e("el", "ell", "gre", &["Greek"]),
    e("gu", "guj", "", &["Gujarati"]),
    e("he", "heb", "", &["Hebrew"]),
    e("hi", "hin", "", &["Hindi"]),
    e("hu", "hun", "", &["Hungarian"]),
    e("is", "isl", "ice", &["Icelandic"]),
    e("id", "ind", "", &["Indonesian"]),
    e("ga", "gle", "", &["Irish"]),
    e("it", "ita", "", &["Italian"]),
    e("ja", "jpn", "", &["Japanese"]),
    e("kn", "kan", "", &["Kannada"]),
    e("kk", "kaz", "", &["Kazakh"]),
    e("km", "khm", "", &["Khmer"]),
    e("ko", "kor", "", &["Korean"]),
    e("ku", "kur", "", &["Kurdish"]),
    e("lo", "lao", "", &["Lao"]),
    e("la", "lat", "", &["Latin"]),
    e("lv", "lav", "", &["Latvian"]),
    e("lt", "lit", "", &["Lithuanian"]),
    e("mk", "mkd", "mac", &["Macedonian"]),
    e("ms", "msa", "may", &["Malay"]),
    e("ml", "mal", "", &["Malayalam"]),
    e("mt", "mlt", "", &["Maltese"]),
    e("mi", "mri", "mao", &["Maori"]),
    e("mr", "mar", "", &["Marathi"]),
    e("mn", "mon", "", &["Mongolian"]),
    e("ne", "nep", "", &["Nepali"]),
    e("no", "nor", "", &["Norwegian"]),
    e("nb", "nob", "", &["Norwegian Bokmal", "Bokmal"]),
    e("nn", "nno", "", &["Norwegian Nynorsk", "Nynorsk"]),
    e("fa", "fas", "per", &["Persian", "Farsi"]),
    e("pl", "pol", "", &["Polish"]),
    e("pt", "por", "", &["Portuguese"]),
    e("pa", "pan", "", &["Punjabi"]),
    e("ro", "ron", "rum", &["Romanian"]),
    e("ru", "rus", "", &["Russian"]),
    e("sr", "srp", "", &["Serbian"]),
    e("si", "sin", "", &["Sinhala"]),
    e("sk", "slk", "slo", &["Slovak"]),
    e("sl", "slv", "", &["Slovenian", "Slovene"]),
    e("so", "som", "", &["Somali"]),
    e("es", "spa", "", &["Spanish", "Castilian"]),
    e("sw", "swa", "", &["Swahili"]),
    e("sv", "swe", "", &["Swedish"]),
    e("ta", "tam", "", &["Tamil"]),
    e("te", "tel", "", &["Telugu"]),
    e("th", "tha", "", &["Thai"]),
    e("bo", "bod", "tib", &["Tibetan"]),
    e("tr", "tur", "", &["Turkish"]),
    e("uk", "ukr", "", &["Ukrainian"]),
    e("ur", "urd", "", &["Urdu"]),
    e("uz", "uzb", "", &["Uzbek"]),
    e("vi", "vie", "", &["Vietnamese"]),
    e("cy", "cym", "wel", &["Welsh"]),
    e("yi", "yid", "", &["Yiddish"]),
    e("zu", "zul", "", &["Zulu"]),
];

/// Names that mean a language and a region at once.
const COMBINED: &[(&str, &str, &str)] = &[
    ("brazilian", "pt", "BR"),
    ("brazilian portuguese", "pt", "BR"),
    ("latin american spanish", "es", "419"),
    ("latino", "es", "419"),
    ("simplified chinese", "zh", "Hans"),
    ("traditional chinese", "zh", "Hant"),
];

fn entry(code: &str) -> Option<&'static Entry> {
    TABLE.iter().find(|e| e.code() == code)
}

impl Entry {
    fn code(&self) -> &'static str {
        if self.one.is_empty() { self.t } else { self.one }
    }
}

fn lookup(s: &str) -> Option<&'static Entry> {
    let l = s.to_ascii_lowercase();
    TABLE.iter().find(|e| {
        (!e.one.is_empty() && e.one == l)
            || e.t == l
            || (!e.b.is_empty() && e.b == l)
            || e.names.iter().any(|n| n.eq_ignore_ascii_case(&l))
    })
}

/// The language `s` names: an ISO 639-1 or 639-2 code, an English name, either with a
/// region or script ("pt-BR", "zh_Hans", "Portuguese (Brazil)"). None for unknown
/// languages and for "und", "mul" and the like.
pub fn normalize(s: &str) -> Option<LangCode> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    if let Some(&(_, code, region)) = COMBINED.iter().find(|(n, ..)| *n == lower) {
        return Some(LangCode { code, region: Some(region.to_owned()) });
    }
    if let Some(e) = lookup(s) {
        return Some(LangCode { code: e.code(), region: None });
    }
    // "Portuguese (Brazil)"
    if let Some((name, rest)) = s.split_once('(') {
        let e = lookup(name.trim())?;
        let region = rest.trim_end_matches(')').trim();
        return Some(LangCode { code: e.code(), region: region_code(region) });
    }
    // "pt-BR", "zh_Hans", "sr-Latn-RS": the language, then the first subtag that reads as a
    // region or script.
    let mut parts = s.split(['-', '_']);
    let e = lookup(parts.next()?)?;
    let region = parts.find_map(region_code);
    Some(LangCode { code: e.code(), region })
}

const REGIONS: &[(&str, &str)] = &[
    ("BR", "Brazil"),
    ("PT", "Portugal"),
    ("US", "US"),
    ("GB", "UK"),
    ("AU", "Australia"),
    ("CA", "Canada"),
    ("ES", "Spain"),
    ("MX", "Mexico"),
    ("419", "Latin America"),
    ("AR", "Argentina"),
    ("FR", "France"),
    ("BE", "Belgium"),
    ("CH", "Switzerland"),
    ("AT", "Austria"),
    ("DE", "Germany"),
    ("CN", "China"),
    ("TW", "Taiwan"),
    ("HK", "Hong Kong"),
    ("SG", "Singapore"),
    ("Hans", "Simplified"),
    ("Hant", "Traditional"),
    ("Latn", "Latin"),
    ("Cyrl", "Cyrillic"),
];

/// A region or script in our table, by code or name ("BR", "Brazil", "hans"), as its code.
pub(crate) fn known_region(s: &str) -> Option<&'static str> {
    REGIONS.iter().find(|(c, n)| c.eq_ignore_ascii_case(s) || n.eq_ignore_ascii_case(s)).map(|&(c, _)| c)
}

fn region_name(code: &str) -> Option<&'static str> {
    REGIONS.iter().find(|(c, _)| c.eq_ignore_ascii_case(code)).map(|&(_, n)| n)
}

/// A region or script subtag in its usual case ("BR", "419", "Hans"), from a code or a
/// name we know ("Brazil", "Simplified").
fn region_code(s: &str) -> Option<String> {
    if let Some(c) = known_region(s) {
        return Some(c.to_owned());
    }
    let ok = match s.len() {
        2 => s.chars().all(|c| c.is_ascii_alphabetic()),
        3 => s.chars().all(|c| c.is_ascii_digit()),
        4 => s.chars().all(|c| c.is_ascii_alphabetic()),
        _ => false,
    };
    ok.then(|| {
        if s.len() == 4 {
            let mut c = s.to_ascii_lowercase();
            c[..1].make_ascii_uppercase();
            c
        } else {
            s.to_ascii_uppercase()
        }
    })
}

/// The English name of a language tag, or None if it isn't one.
pub fn display_name(s: &str) -> Option<String> {
    normalize(s).map(|l| l.display_name())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(s: &str) -> Option<String> {
        normalize(s).map(|l| l.to_string())
    }

    #[test]
    fn codes_and_names_meet() {
        for s in ["en", "eng", "English", "ENGLISH", " english "] {
            assert_eq!(n(s).as_deref(), Some("en"), "{s}");
        }
        assert_eq!(n("fre").as_deref(), Some("fr"));
        assert_eq!(n("fra").as_deref(), Some("fr"));
        assert_eq!(n("ger").as_deref(), Some("de"));
        assert_eq!(n("chi").as_deref(), Some("zh"));
        assert_eq!(n("Farsi").as_deref(), Some("fa"));
        assert_eq!(n("yue").as_deref(), Some("yue"));
        assert_eq!(n("Cantonese").as_deref(), Some("yue"));
        assert_eq!(n("und"), None);
        assert_eq!(n("forced"), None);
        assert_eq!(n(""), None);
    }

    #[test]
    fn regions_and_scripts() {
        assert_eq!(n("pt-BR").as_deref(), Some("pt-BR"));
        assert_eq!(n("pt_br").as_deref(), Some("pt-BR"));
        assert_eq!(n("es-419").as_deref(), Some("es-419"));
        assert_eq!(n("zh-hans").as_deref(), Some("zh-Hans"));
        assert_eq!(n("Portuguese (Brazil)").as_deref(), Some("pt-BR"));
        assert_eq!(n("Brazilian").as_deref(), Some("pt-BR"));
        assert_eq!(n("en-US").as_deref(), Some("en-US"));
    }

    #[test]
    fn matching_ignores_a_missing_region() {
        let en = normalize("eng").unwrap();
        assert!(en.matches(&normalize("en-US").unwrap()));
        assert!(normalize("en-US").unwrap().matches(&en));
        assert!(!normalize("en-US").unwrap().matches(&normalize("en-GB").unwrap()));
        assert!(!en.matches(&normalize("fr").unwrap()));
    }

    #[test]
    fn display_names() {
        assert_eq!(display_name("eng").as_deref(), Some("English"));
        assert_eq!(display_name("pt-BR").as_deref(), Some("Portuguese (Brazil)"));
        assert_eq!(display_name("zh-Hant").as_deref(), Some("Chinese (Traditional)"));
        assert_eq!(normalize("fr").unwrap().iso639_2(), "fre");
        assert_eq!(normalize("en").unwrap().iso639_2(), "eng");
    }
}
