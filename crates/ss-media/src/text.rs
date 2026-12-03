//! Text encodings of subtitle files: a BOM if there is one, valid UTF-8 if it is, and
//! otherwise chardetng's guess (it's made for legacy web text, which old .srt files are much
//! like: cp1252, cp1251, Shift-JIS, GBK, Big5...).

use encoding_rs::{Encoding, UTF_8};

/// Text in whatever encoding, as UTF-8 (without a BOM), with the encoding it was in.
pub fn decode_text(bytes: &[u8]) -> (String, &'static Encoding) {
    let (encoding, body) = match Encoding::for_bom(bytes) {
        Some((encoding, bom)) => (encoding, &bytes[bom..]),
        None if std::str::from_utf8(bytes).is_ok() => (UTF_8, bytes),
        None => {
            // ISO-2022-JP is a 7-bit encoding, so allowing it could misread plain ASCII
            // text; it's rare in subtitle files.
            let mut detector = chardetng::EncodingDetector::new(chardetng::Iso2022JpDetection::Deny);
            detector.feed(bytes, true);
            (detector.guess(None, chardetng::Utf8Detection::Allow), bytes)
        }
    };
    let (text, _) = encoding.decode_without_bom_handling(body);
    (text.into_owned(), encoding)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(text: &str, encoding: &'static Encoding) -> Vec<u8> {
        let (bytes, _, unmappable) = encoding.encode(text);
        assert!(!unmappable);
        bytes.into_owned()
    }

    const SRT_FR: &str = "1\r\n00:00:01,000 --> 00:00:03,000\r\nÇa va très bien, merci. Où est le café ?\r\n\r\n2\r\n00:00:04,000 --> 00:00:06,000\r\nC'était déjà l'été, à côté de la forêt.\r\n";
    const SRT_RU: &str = "1\r\n00:00:01,000 --> 00:00:03,000\r\nПривет, как дела? Я не знаю, что сказать.\r\n\r\n2\r\n00:00:04,000 --> 00:00:06,000\r\nЭто было очень хорошо, спасибо большое.\r\n";
    const SRT_JA: &str = "1\r\n00:00:01,000 --> 00:00:03,000\r\nこんにちは、元気ですか？今日はいい天気ですね。\r\n\r\n2\r\n00:00:04,000 --> 00:00:06,000\r\n私の名前は田中です。よろしくお願いします。\r\n";

    #[test]
    fn utf8_with_and_without_bom() {
        let (text, enc) = decode_text(SRT_FR.as_bytes());
        assert_eq!((text.as_str(), enc), (SRT_FR, UTF_8));
        let mut bom = b"\xEF\xBB\xBF".to_vec();
        bom.extend_from_slice(SRT_RU.as_bytes());
        let (text, enc) = decode_text(&bom);
        assert_eq!((text.as_str(), enc), (SRT_RU, UTF_8));
    }

    #[test]
    fn utf16_by_bom() {
        let mut bytes = vec![0xFF, 0xFE];
        for unit in SRT_JA.encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        let (text, enc) = decode_text(&bytes);
        assert_eq!(text, SRT_JA);
        assert_eq!(enc, encoding_rs::UTF_16LE);
    }

    #[test]
    fn detects_legacy_encodings() {
        for (text, encoding) in
            [(SRT_FR, encoding_rs::WINDOWS_1252), (SRT_RU, encoding_rs::WINDOWS_1251), (SRT_JA, encoding_rs::SHIFT_JIS)]
        {
            let (decoded, detected) = decode_text(&encode(text, encoding));
            assert_eq!(detected, encoding, "{text}");
            assert_eq!(decoded, text);
        }
    }

    #[test]
    fn plain_ascii_is_unchanged() {
        let (text, _) = decode_text(b"1\n00:00:01,000 --> 00:00:02,000\nHello\n");
        assert_eq!(text, "1\n00:00:01,000 --> 00:00:02,000\nHello\n");
    }
}
