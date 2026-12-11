"""The BWT of a genome collection and the two questions we ask of it.

text           how genomes become the indexed string (terminators, both
               strands), the encoded text every builder starts from, and the
               two arrays every builder returns: BWT and document array
construction   three ways to build those arrays
fm_index       BwtIndex: backward search, read assignment and similarity
               from run counts (two methods), with a subclass for each way of
               keeping the BWT: PlainBwtIndex (baseline) and RunLengthBwtIndex
               (run_length)
stores         the numba code of those two: encoding and rank

"""

from .fm_index import BwtIndex, PlainBwtIndex, RunLengthBwtIndex
