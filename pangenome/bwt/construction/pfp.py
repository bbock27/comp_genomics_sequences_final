"""Prefix-free parsing: the BWT without the suffix array of the text.

After Boucher, Gagie, Kuhnle, Langmead, Manzini and Mun, "Prefix-free
parsing for building big BWTs" (2019). Every other builder here sorts all
the suffixes of the collection, so it needs several bytes of working memory
per character. Prefix-free parsing sorts two much smaller things instead,
and they are small exactly when the genomes are similar.

The parse. Slide a window of W characters over the text and hash it. Where
the hash is 0 modulo P the window is a trigger string, about one position in
P. Cut the text into phrases that each run from one trigger string to the
end of the next, so neighbouring phrases overlap by W characters. (The first
phrase starts at the start of the text; W padding characters after the text
form the last trigger string.) This gives

    the dictionary   the distinct phrases
    the parse        the text as a sequence of phrase numbers

Whether a window is a trigger depends only on its own characters, so the
same stretch of sequence is cut at the same places in every genome that has
it. A genome that differs from another in one base gives one or two new
phrases and reuses all the others: the dictionary grows with the amount of
new sequence, not with the number of genomes, and the parse is about P times
shorter than the text.

Why that is enough. Every text position lies in exactly one phrase more than
W characters before that phrase's end, so every suffix of the text starts
with a phrase suffix longer than W. No such phrase suffix is the start of
another one: it ends with a trigger string and has none before that except
possibly at its very start. So two text suffixes are ordered by

    1. their phrase suffixes, compared as strings, and if those are equal
    2. what follows, which is the order of the parse from the next phrase on.

Part 1 comes from the suffix array of the dictionary and part 2 from the
suffix array of the parse. Both are built with SA-IS, on inputs far smaller
than the text.

Writing the BWT. Go through the phrase suffixes in sorted order. For each,
every occurrence in the parse of a phrase that ends with it is one BWT row.
The rows of one phrase are already in order in the parse's suffix array. If
several different phrases end with the same suffix, their occurrences are
merged by the rank of the parse suffix that follows each one. The row's
character is the one before the phrase suffix: inside the phrase, or for a
whole phrase the character before that occurrence in the text.

The document array, which the paper does not build, falls out of the same
walk: the sequence an occurrence starts in, plus the terminators that the
phrase has before the suffix.

Sequences are separated by their own terminators as everywhere else in this
project; to the parse a terminator is just another character.

STATS holds the sizes of the last build.
"""

from __future__ import annotations

import numpy as np
from numba import njit, types
from numba.typed import Dict

from ..text import LIMIT, collection_text, encode, genome_of
from .sais32 import sais_int32
from .sais_compact import sais_narrow_text

W = 10    # window length
P = 100   # one window in P is a trigger string
_PRIME = 1999999973
_BASE = 256
STATS: dict = {}  # of the last build: text, parse, phrases, dictionary (characters)


@njit(cache=True)
def _scan(text, w, p, out):
    """Starts of the trigger windows after position 0, in order. Fills out if
    it is long enough; returns how many there are."""
    n = len(text)
    top = 1
    for _ in range(w - 1):
        top = (top * _BASE) % _PRIME
    h = 0
    for i in range(w):
        h = (h * _BASE + (np.int64(text[i]) if i < n else 0)) % _PRIME
    count = 0
    for i in range(n):
        if i > 0 and h % p == 0:
            if count < len(out):
                out[count] = i
            count += 1
        leaving = np.int64(text[i])
        entering = np.int64(text[i + w]) if i + w < n else 0
        h = (h + _PRIME - (leaving * top) % _PRIME) % _PRIME
        h = (h * _BASE + entering) % _PRIME
    return count


@njit(cache=True)
def _parse(text, ends, w, lowest_base):
    """Cut the text at the trigger windows. ends[j] is the start of the
    window that ends phrase j (the last one is len(text): the padding).

    Returns (parse, first, lengths, before, sequence): parse[j] numbers the
    phrases in order of first appearance; phrase k is the lengths[k]
    characters from first[k] (padding past the end of the text). before[j]
    is 1 to 4 for the base before occurrence j and 0 for a terminator;
    sequence[j] is the sequence its first character is in.
    """
    n = len(text)
    m = len(ends)
    table = Dict.empty(types.int64, types.int64)
    parse = np.empty(m, dtype=np.int32)
    first = np.empty(m, dtype=np.int64)
    lengths = np.empty(m, dtype=np.int64)
    before = np.zeros(m, dtype=np.uint8)
    sequence = np.zeros(m, dtype=np.int64)
    distinct = 0
    start = 0
    terminators = 0  # in text[:counted]
    counted = 0
    for j in range(m):
        while counted < start:
            if text[counted] < lowest_base:
                terminators += 1
            counted += 1
        sequence[j] = terminators
        if start > 0 and text[start - 1] >= lowest_base:
            before[j] = text[start - 1] - lowest_base + 1
        end = ends[j] + w
        h = np.uint64(1469598103934665603)
        for x in range(start, end):
            c = np.uint64(text[x]) if x < n else np.uint64(0)
            h = (h ^ c) * np.uint64(1099511628211)
        key = np.int64(h)
        if key in table:
            k = table[key]
            same = lengths[k] == end - start
            if same:
                for x in range(end - start):
                    a = text[first[k] + x] if first[k] + x < n else 0
                    b = text[start + x] if start + x < n else 0
                    if a != b:
                        same = False
                        break
            if not same:
                raise ValueError("two different phrases have the same hash")
        else:
            k = distinct
            table[key] = k
            first[k] = start
            lengths[k] = end - start
            distinct += 1
        parse[j] = k
        start = ends[j]
    return parse, first[:distinct].copy(), lengths[:distinct].copy(), before, sequence


@njit(cache=True)
def _fill_dictionary(text, first, lengths, lowest_base, dictionary, owner, starts, terminators_before):
    """Write the phrases one after another: characters shifted up by 2
    (padding becomes 2), 1 after each phrase, 0 at the very end. owner[x] is
    the phrase of dictionary position x (-1 between phrases);
    terminators_before[x] counts the terminators of that phrase before x."""
    n = len(text)
    x = 0
    for k in range(len(first)):
        starts[k] = x
        seen = 0
        for y in range(lengths[k]):
            c = text[first[k] + y] if first[k] + y < n else 0
            dictionary[x] = c + 2
            owner[x] = k
            terminators_before[x] = seen
            if 0 < c < lowest_base:
                seen += 1
            x += 1
        dictionary[x] = 1
        owner[x] = -1
        x += 1
    dictionary[x] = 0
    owner[x] = -1


@njit(cache=True)
def _lcp(text, sa):
    """lcp[i] = characters that suffixes sa[i - 1] and sa[i] have in common (Kasai et al.)."""
    n = len(text)
    rank = np.empty(n, dtype=np.int32)
    for i in range(n):
        rank[sa[i]] = i
    lcp = np.zeros(n, dtype=np.int32)
    h = 0
    for position in range(n):
        r = rank[position]
        if r > 0:
            other = sa[r - 1]
            while position + h < n and other + h < n and text[position + h] == text[other + h]:
                h += 1
            lcp[r] = h
            if h > 0:
                h -= 1
        else:
            h = 0
    return lcp


@njit(cache=True)
def _phrase_ranks(sa, owner, starts, count):
    """rank[k] = position of phrase k among the phrases in lexicographic order."""
    rank = np.empty(count, dtype=np.int32)
    following = 0
    for i in range(len(sa)):
        k = owner[sa[i]]
        if k >= 0 and sa[i] == starts[k]:
            rank[k] = following
            following += 1
    return rank


@njit(cache=True)
def _write(dictionary, sa, lcp, owner, starts, lengths, terminators_before, w, lowest_base, rank, parse_sa,
           group, parse_rank, before, sequence, bwt, doc):
    """Fill bwt and doc (sequence index of each row); see the module docstring.

    parse_sa lists the parse positions in the order of their suffixes; the
    occurrences of the phrase with rank r are parse_sa[group[r]:group[r + 1]].
    parse_rank[j] is the rank of the parse suffix that starts at phrase j.
    """
    row = 0
    n = len(sa)
    i = 0
    while i < n:
        position = sa[i]
        k = owner[position]
        if k < 0:
            i += 1
            continue
        offset = position - starts[k]
        remaining = lengths[k] - offset
        if remaining <= w:  # too short to order text suffixes; those belong to the next phrase
            i += 1
            continue
        end = i + 1  # sa[i:end] are the phrases that end with this same suffix
        while end < n:
            k2 = owner[sa[end]]
            if k2 < 0 or lengths[k2] - (sa[end] - starts[k2]) != remaining or lcp[end] < remaining:
                break
            end += 1
        if end == i + 1:
            r = rank[k]
            inside = np.uint8(0)
            if offset > 0:
                c = np.int64(dictionary[position - 1]) - 2
                if c >= lowest_base:
                    inside = np.uint8(c - lowest_base + 1)
            for x in range(group[r], group[r + 1]):
                j = parse_sa[x]
                bwt[row] = inside if offset > 0 else before[j]
                doc[row] = sequence[j] + terminators_before[position]
                row += 1
        else:
            total = 0
            for member in range(i, end):
                r = rank[owner[sa[member]]]
                total += group[r + 1] - group[r]
            keys = np.empty(total, dtype=np.int64)
            characters = np.empty(total, dtype=np.uint8)
            sequences = np.empty(total, dtype=np.int64)
            filled = 0
            for member in range(i, end):
                position = sa[member]
                k = owner[position]
                offset = position - starts[k]
                inside = np.uint8(0)
                if offset > 0:
                    c = np.int64(dictionary[position - 1]) - 2
                    if c >= lowest_base:
                        inside = np.uint8(c - lowest_base + 1)
                r = rank[k]
                for x in range(group[r], group[r + 1]):
                    j = parse_sa[x]
                    keys[filled] = parse_rank[j + 1]
                    characters[filled] = inside if offset > 0 else before[j]
                    sequences[filled] = sequence[j] + terminators_before[position]
                    filled += 1
            order = np.argsort(keys)
            for x in range(total):
                bwt[row] = characters[order[x]]
                doc[row] = sequences[order[x]]
                row += 1
        i = end
    return row


def build_bwt_pfp(genomes: list[str], both_strands: bool = False, w: int = W, p: int = P):
    """Return (bwt, doc) for the collection; same output as every builder in pangenome.bwt.construction."""
    sym, sequence_of = encode(genomes, both_strands)
    n = len(sym)
    if n > LIMIT:
        raise ValueError(f"text of {n:,} characters is too long for 32-bit positions")
    doc_type = sequence_of.dtype
    text, alphabet = collection_text(sym, sequence_of, False)
    del sym, sequence_of
    lowest_base = alphabet - 4  # terminators are 1 .. lowest_base - 1

    # the parse and the dictionary
    ends = np.empty(_scan(text, w, p, np.empty(0, dtype=np.int64)) + 1, dtype=np.int64)
    _scan(text, w, p, ends)
    ends[-1] = n
    parse, first, lengths, before, sequence = _parse(text, ends, w, lowest_base)
    del ends
    size = int(lengths.sum()) + len(lengths) + 1
    width = np.uint8 if alphabet + 2 <= 256 else np.uint16 if alphabet + 2 <= 65536 else np.int32
    dictionary = np.empty(size, dtype=width)
    owner = np.empty(size, dtype=np.int32)
    starts = np.empty(len(lengths), dtype=np.int64)
    terminators_before = np.empty(size, dtype=np.int32)
    _fill_dictionary(text, first, lengths, lowest_base, dictionary, owner, starts, terminators_before)
    del text, first
    STATS.update(text=n, parse=len(parse), phrases=len(lengths), dictionary=size)

    # order of the phrase suffixes, and of the phrases themselves
    sa = np.empty(size, dtype=np.int32)
    sais_narrow_text(dictionary, np.int64(alphabet + 2), sa)
    lcp = _lcp(dictionary, sa)
    rank = _phrase_ranks(sa, owner, starts, len(lengths))

    # order of the parse suffixes; phrase numbers by rank, 0 marks the end
    numbered = np.empty(len(parse) + 1, dtype=np.int32)
    numbered[:-1] = rank[parse] + 1
    numbered[-1] = 0
    del parse
    parse_sa = np.empty(len(numbered), dtype=np.int32)
    sais_int32(numbered, np.int64(len(lengths) + 1), parse_sa)
    parse_rank = np.empty(len(numbered), dtype=np.int32)
    parse_rank[parse_sa] = np.arange(len(numbered), dtype=np.int32)
    group = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(np.bincount(numbered[:-1] - 1, minlength=len(lengths)), out=group[1:])
    del numbered

    bwt = np.empty(n, dtype=np.uint8)
    doc = np.empty(n, dtype=doc_type)
    rows = _write(dictionary, sa, lcp, owner, starts, lengths, terminators_before, w, lowest_base, rank,
                  parse_sa[1:], group, parse_rank, before, sequence, bwt, doc)
    if rows != n:
        raise RuntimeError(f"prefix-free parsing wrote {rows} rows for {n} characters")
    return bwt, genome_of(doc, both_strands)
