use regex::Regex;
use std::sync::LazyLock;

// The Split step serialized in Inkling's tokenizer.json. HF identification uses its exact text.
pub(super) const PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

static TOKEN: LazyLock<Regex> = LazyLock::new(|| {
    // The sole lookahead occurs in the final whitespace alternatives. Match the run here and
    // apply its end condition below so the last space can prefix the next word.
    let regular = PATTERN.strip_suffix(r"|\s+(?!\S)|\s+").unwrap();
    Regex::new(&format!(r"^(?:{regular}|(?P<space>\s+))")).unwrap()
});

pub(super) fn split(mut text: &str) -> Vec<String> {
    let mut words = Vec::new();
    while !text.is_empty() {
        let hit = TOKEN.captures(text).expect("o200k covers every code point");
        let mut end = hit.get(0).unwrap().end();
        if end < text.len()
            && let Some(space) = hit.name("space")
            && let Some((last, _)) = space.as_str().char_indices().next_back()
            && last != 0
        {
            end = last;
        }
        let (word, rest) = text.split_at(end);
        words.push(word.to_owned());
        text = rest;
    }
    words
}

#[cfg(test)]
mod tests {
    use super::split;

    #[test]
    fn word_case_contractions_numbers_and_whitespace() {
        assert_eq!(
            split("we'RE  \tABCdefXY ١٢٣٤!/\r\n"),
            ["we'RE", "  ", "\tABCdef", "XY", " ", "١٢٣", "٤", "!/\r\n"]
        );
        assert_eq!(split("a\u{a0}\u{a0}b  "), ["a", "\u{a0}", "\u{a0}b", "  "]);
        assert_eq!(split("Élan中aBCd"), ["Élan中a", "BCd"]);
    }
}
