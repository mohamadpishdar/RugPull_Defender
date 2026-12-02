"""Forta-style rug-pull rule groups (W2): eleven groups with fixed severity weights."""
import re

RULES = [
    (r'\bmint\s*\(|_mint|mintFrom', 2.5),                                   # minting
    (r'\b_burn|burnFrom|destroyTokens', 2.0),                                # burning
    (r'\bblacklist|isBlacklisted', 3.0),                                     # blacklisting
    (r'\bfreezeAccount|isFrozen', 2.5),                                      # account freezing
    (r'\bonlyOwner|owner\b|Ownable', 2.0),                                   # owner-only access
    (r'\bsetFee|setTax|taxFee|_tax', 2.5),                                   # fee and tax setters
    (r'\b(withdraw|drain|emergencyWithdraw|drainAll|sweep)', 3.0),           # withdrawal and draining
    (r'\btransferOwnership|_owner\s*=', 2.0),                                # ownership transfer
    (r'\bupgradeTo|_implementation', 2.5),                                   # proxy upgrades
    (r'\.call\(|delegatecall', 2.5),                                         # low-level calls
    (r'\bassembly\s*\{', 1.5),                                               # inline assembly
]


def in_code_context(code, pattern):
    """True if the pattern occurs in a code line, ignoring the text of single-line comments."""
    for line in code.split('\n'):
        if '//' in line:
            line = line.split('//')[0]
        if line.strip() and re.search(pattern, line, re.IGNORECASE):
            return True
    return False
