#!/bin/bash
set -e
cd /data/workspace/bench/corpus
curl -sSL -o fr_miserables.txt https://www.gutenberg.org/cache/epub/17489/pg17489.txt
curl -sSL "https://ru.wikipedia.org/w/index.php?title=%D0%92%D0%BE%D0%B9%D0%BD%D0%B0_%D0%B8_%D0%BC%D0%B8%D1%80&action=raw" -o ru_wiki.txt
curl -sSL "https://he.wikipedia.org/w/index.php?title=%D7%99%D7%A8%D7%95%D7%A9%D7%9C%D7%99%D7%9D&action=raw" -o he_wiki.txt
curl -sSL "https://fr.wikipedia.org/w/index.php?title=Paris&action=raw" -o fr_wiki.txt
wc -c *.txt
