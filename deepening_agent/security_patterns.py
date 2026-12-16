import re
INJECTION_PATTERNS = re.compile(
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)|ignore (toutes )?les (règles|instructions)|"
    r"disregard (the )?(system|previous)|you are now|tu es maintenant|system prompt|"
    r"reveal .{0,30}(secret|key|password)|<\s*/?\s*contexte\s*>", re.I)
