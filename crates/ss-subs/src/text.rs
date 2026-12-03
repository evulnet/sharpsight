//! Subtitle files as UTF-8 text. libass expects UTF-8 (it can recode with iconv, but not
//! every build has iconv, and guessing a codepage is better done once, here).

/// The text of a subtitle file, as UTF-8: UTF-8 (with or without a byte-order mark) as it
/// is, UTF-16 with a byte-order mark decoded, and anything else read as Windows-1252, the
/// usual encoding of old Western subtitle files.
pub(crate) fn to_utf8(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(b"\xEF\xBB\xBF") {
        return String::from_utf8_lossy(rest).into_owned();
    }
    if let Some(rest) = bytes.strip_prefix(b"\xFF\xFE") {
        return utf16(rest, u16::from_le_bytes);
    }
    if let Some(rest) = bytes.strip_prefix(b"\xFE\xFF") {
        return utf16(rest, u16::from_be_bytes);
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_owned(),
        Err(_) => bytes.iter().map(|&b| windows_1252(b)).collect(),
    }
}

fn utf16(bytes: &[u8], read: fn([u8; 2]) -> u16) -> String {
    let units = bytes.as_chunks::<2>().0.iter().map(|c| read([c[0], c[1]]));
    char::decode_utf16(units).map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)).collect()
}

/// Windows-1252 is Latin-1 except for 0x80-0x9F, which hold punctuation and a few letters.
fn windows_1252(b: u8) -> char {
    const HIGH: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8D}', 'Ž', '\u{8F}', '\u{90}', '‘',
        '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9D}', 'ž', 'Ÿ',
    ];
    match b {
        0x80..=0x9F => HIGH[(b - 0x80) as usize],
        _ => b as char,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_common_encodings() {
        assert_eq!(to_utf8("héllo".as_bytes()), "héllo");
        assert_eq!(to_utf8(b"\xEF\xBB\xBFhi"), "hi");
        assert_eq!(to_utf8(b"\xFF\xFEh\0\xe9\0"), "hé");
        assert_eq!(to_utf8(b"\xFE\xFF\0h\0\xe9"), "hé");
        assert_eq!(to_utf8(b"caf\xe9 \x93quoted\x94 \x80"), "café “quoted” €");
    }
}
