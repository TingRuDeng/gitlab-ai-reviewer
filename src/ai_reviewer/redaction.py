"""Secret 脱敏与提示词控制标签清洗；仅依赖 Python 标准库。"""

import ast
import hashlib
import io
import json
import re
import shlex
import tokenize
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import cast

_SOURCE_CODE_SUFFIXES = frozenset(
    {
        ".bash",
        ".c",
        ".cc",
        ".clj",
        ".cljs",
        ".cpp",
        ".cjs",
        ".cs",
        ".cxx",
        ".dart",
        ".erl",
        ".ex",
        ".exs",
        ".fish",
        ".fs",
        ".fsi",
        ".fsx",
        ".go",
        ".groovy",
        ".h",
        ".hh",
        ".hpp",
        ".hrl",
        ".hxx",
        ".java",
        ".js",
        ".jsx",
        ".kt",
        ".kts",
        ".lua",
        ".m",
        ".mm",
        ".mjs",
        ".php",
        ".pl",
        ".pm",
        ".proto",
        ".ps1",
        ".py",
        ".pyi",
        ".r",
        ".rb",
        ".rs",
        ".scala",
        ".sh",
        ".sol",
        ".sql",
        ".svelte",
        ".swift",
        ".tf",
        ".ts",
        ".tsx",
        ".vb",
        ".vue",
        ".zsh",
    }
)

_HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_ASSIGNMENT_NAME = r"[A-Za-z_][A-Za-z0-9_.-]*"
# Only a standalone ``=`` separates an assignment.  Comparison and arrow
# operators such as ``==``, ``!=``, ``<=``, ``>=`` and ``=>`` are control-flow
# syntax, while ``:`` remains available for YAML/JSON/INI/object properties and
# still passes through ``is_source_structural_colon``.
_ASSIGNMENT_SEPARATOR = r"(?::|(?<![=!<>])=(?![=>]))"
_GENERIC_SENSITIVE_NAMES = frozenset(
    {
        "auth",
        "session",
        "cookie",
        "signature",
        "credential",
        # These words can describe security-sensitive material, but are also
        # commonly used as boolean/configuration flags.  Treat their safe
        # scalar values like the other generic names so redaction does not
        # destroy surrounding control flow.
        "private",
        "encryption",
        "decryption",
        "master",
        "signing",
        "fernet",
        "hmac",
    }
)
_SENSITIVE_NAME_TOKENS = frozenset(
    {
        "password",
        "passwd",
        "pass",
        "pwd",
        "pw",
        "secret",
        "token",
        "credential",
        "credentials",
        "signature",
        "authorization",
        "auth",
        "session",
        "cookie",
        "private",
        "signing",
        "encryption",
        "decryption",
        "master",
        "fernet",
        "hmac",
        "apikey",
        "passphrase",
        "salt",
        "pepper",
        "dsn",
    }
)
_SENSITIVE_NAME_TOKEN_COMBINATIONS = (
    frozenset({"app", "key"}),
    frozenset({"jwt", "key"}),
    frozenset({"ssh", "key"}),
    frozenset({"deploy", "key"}),
    frozenset({"license", "key"}),
    frozenset({"stripe", "key"}),
    frozenset({"github", "pat"}),
    frozenset({"otp", "seed"}),
    frozenset({"connection", "string"}),
    frozenset({"mongo", "uri"}),
)
_SENSITIVE_NAME_SUBSTRINGS = (
    "api_key",
    "access_key",
    "access_token",
    "client_secret",
    "client_key",
    "private_key",
)
_SENSITIVE_FUSED_NAME_END = re.compile(
    r"(?:password|passwd|passphrase|secret|token|apikey|credential)(?:s|\d+)?$"
)
_SENSITIVE_FUSED_PASS_END = re.compile(
    r"(?:db|database|smtp|redis|cache|mail|user|admin|root|app|service|client|server)"
    r"pass(?:s|\d+)?$"
)
_SAFE_SENSITIVE_METADATA_SUFFIXES = frozenset(
    {
        "secret_type",
        "secret_kind",
        "secret_mode",
        "secret_format",
        "secret_length",
        "secret_count",
        "secret_enabled",
        "secret_required",
        "secret_optional",
        "token_type",
        "token_kind",
        "token_mode",
        "token_format",
        "token_length",
        "token_count",
        "token_enabled",
        "token_required",
        "token_optional",
    }
)
_SHELL_PARAMETER_NAME = r"(?:[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[@*?$!#-])"
_SHELL_SIMPLE_PARAMETER_REFERENCE = (
    rf"\$(?:{_SHELL_PARAMETER_NAME}|\{{{_SHELL_PARAMETER_NAME}(?::-[ \t]*)?\}})"
)
_SHELL_PARAMETER_REFERENCE = (
    rf"(?:{_SHELL_SIMPLE_PARAMETER_REFERENCE}|"
    rf"\$\{{{_SHELL_PARAMETER_NAME}\[[0-9]+\]\}}|"
    rf"\$\{{{_SHELL_PARAMETER_NAME}%%\[\[:space:\]\]\*\}})"
)
_SHELL_PARAMETER_WITH_DEFAULT = re.compile(
    rf"(?i)(?P<prefix>\$\{{(?P<name>{_SHELL_PARAMETER_NAME})"
    r"(?P<operator>:(?:-|=|\+|\?)|[-=+?]))"
    rf"(?P<value>[^{{}}\r\n]*)\}}"
)
_SHELL_WORD_PART = (
    rf"(?:\$\([^()\r\n]*\)|`[^`\r\n]*`|"
    r"\"(?:\\.|[^\"\\\r\n])*\"|'(?:\\.|[^'\\\r\n])*'|"
    rf"\$\{{[^{{}}\r\n]+\}}|\${_SHELL_PARAMETER_NAME}|"
    r"[^\s,;}'\"\]\)\&|<>]+)"
)
_SHELL_ASSIGNMENT_VALUE = rf"(?:{_SHELL_WORD_PART})+"
_SECRET_ASSIGNMENT = re.compile(
    rf"(?i)(?P<prefix>(?<![A-Za-z0-9_.-])[_-]?[\"']?"
    rf"(?P<name>{_ASSIGNMENT_NAME})[\"']?\s*{_ASSIGNMENT_SEPARATOR}\s*)"
    rf"(?P<value>{_SHELL_ASSIGNMENT_VALUE})"
)
_JSON_KEY_PREFIX = re.compile(r'(?P<prefix>"(?P<key>(?:\\.|[^"\\])*)"\s*:\s*)')
_LOCALIZATION_JSON_STRING_ENTRY = re.compile(
    r'(?P<prefix>^(?:[+\- ]?)\s*"(?P<key>(?:\\.|[^"\\])*)"\s*:\s*)'
    r'(?P<value>"(?:\\.|[^"\\])*")(?P<suffix>\s*,?\s*)$'
)
_LOCALIZATION_DIRECTORIES = frozenset(
    {"i18n", "lang", "langs", "locale", "locales", "translations"}
)
_ISO_639_1_LANGUAGE_CODES = frozenset(
    """
    aa ab ae af ak am an ar as av ay az ba be bg bh bi bm bn bo br bs ca ce ch co cr cs cu
    cv cy da de dv dz ee el en eo es et eu fa ff fi fj fo fr fy ga gd gl gn gu gv ha he hi
    ho hr ht hu hy hz ia id ie ig ii ik io is it iu ja jv ka kg ki kj kk kl km kn ko kr ks
    ku kv kw ky la lb lg li ln lo lt lu lv mg mh mi mk ml mn mr ms mt my na nb nd ne ng nl
    nn no nr nv ny oc oj om or os pa pi pl ps pt qu rm rn ro ru rw sa sc sd se sg si sk sl
    sm sn so sq sr ss st su sv sw ta te tg th ti tk tl tn to tr ts tt tw ty ug uk ur uz ve
    vi vo wa wo xh yi yo za zh zu
    """.split()
)
_LOCALE_FILE_STEM = re.compile(
    r"(?i)^(?P<language>[a-z]{2})"
    r"(?:[-_](?P<script>[a-z]{4}))?"
    r"(?:[-_](?P<region>[a-z]{2}|[0-9]{3}))?$"
)
_SENSITIVE_ASSIGNMENT_PREFIX = re.compile(
    rf"(?i)(?<![A-Za-z0-9_.-])[_-]?[\"']?"
    rf"(?P<name>{_ASSIGNMENT_NAME})[\"']?\s*{_ASSIGNMENT_SEPARATOR}\s*"
)
_BEARER_TOKEN = re.compile(r"(?i)(?P<prefix>\bbearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_BASIC_TOKEN = re.compile(r"(?i)(?P<prefix>\bbasic\s+)[A-Za-z0-9+/=]{8,}")
_AUTH_SCHEME_TOKEN = re.compile(
    r"(?i)(?P<prefix>\b(?:token|apikey|api-key)\s+)[A-Za-z0-9._~+/=-]{8,}"
)
_URL_CREDENTIAL = re.compile(
    r"(?i)(?P<prefix>(?:^[+\- ]?|(?<![a-z0-9+.-]))[a-z][a-z0-9+.-]*://)"
    r"(?P<userinfo>[^/\s]*)(?P<suffix>@)"
)
_TRIPLE_ASSIGNMENT_START = re.compile(
    rf"(?i)(?P<prefix>(?<![A-Za-z0-9_.-])[_-]?[\"']?"
    rf"(?P<name>{_ASSIGNMENT_NAME})[\"']?\s*{_ASSIGNMENT_SEPARATOR}\s*)"
    r"(?P<quote>\"\"\"|''')"
)
_PEM_BEGIN = re.compile(r"-----BEGIN [^-\r\n]+-----")
_PEM_END = re.compile(r"-----END [^-\r\n]+-----")
_XML_SECRET_ELEMENT = re.compile(
    rf"(?i)(?P<open><(?P<name>(?:{_ASSIGNMENT_NAME}:)?{_ASSIGNMENT_NAME})"
    r"(?:\s[^<>]*)?>)(?P<secret>[^<\r\n]*?)(?P<close></(?P=name)\s*>)"
)
_XML_SECRET_TAG_OPEN = re.compile(
    rf"(?i)(?P<prefix><(?P<name>(?:{_ASSIGNMENT_NAME}:)?{_ASSIGNMENT_NAME}))"
    r"(?P<attrs>\s[^<>]*?)?(?P<close>/?>)"
)
_XML_TAG_NAME_PREFIX = re.compile(
    rf"(?i)<(?P<name>(?:{_ASSIGNMENT_NAME}:)?{_ASSIGNMENT_NAME})(?=[\s/>])"
)
_XML_ATTRIBUTE = re.compile(
    r"""(?P<prefix>\s+[A-Za-z_:][A-Za-z0-9_.:-]*\s*=\s*)"""
    r"""(?:(?P<quote>["'])(?P<quoted>[^"']*)(?P=quote)|(?P<bare>[^\s>]+))"""
)
_COMMON_SECRET_TOKENS = (
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b(?:npm_|pypi-)[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
)
# ``\w`` is Unicode-aware in Python.  Secret values are often short or
# non-ASCII (for example, a temporary password in a local-language test), so
# do not restrict the candidate to ASCII when collecting literals for
# cross-context masking.
_SECRET_LITERAL = re.compile(r"(?<![$\w])([^\W_][\w._+/=@:-]{2,})(?!\w)")
_SENSITIVE_OPTION_PREFIX = re.compile(
    r"(?i)(?P<prefix>(?<!\w)--?(?:password|passwd|passphrase|passin|passout|pass|"
    r"secret|token|api[-_]?key|"
    r"access[-_]?key|auth[-_]?(?:key|token)?|private[-_]?key|client[-_]?secret|"
    r"credential(?:s)?|cookie|session)(?:=|\s+))"
)
_SHORT_PASSWORD_OPTION_PREFIX = re.compile(r"(?P<prefix>(?<![\w-])-p(?:=|\s+))")
_ATTACHED_SHORT_PASSWORD_OPTION = re.compile(
    r"(?P<prefix>(?<![\w-])-p)(?![=\s])"
    r"(?P<value>[^\s;|&#<>]+)"
)
_REDIS_PASSWORD_OPTION_PREFIX = re.compile(r"(?P<prefix>(?<![\w-])-a(?:=|\s+))")
_HTPASSWD_BATCH_PASSWORD_PREFIX = re.compile(
    r"(?i)(?P<prefix>(?<![\w-])htpasswd[ \t]+-b[ \t]+"
    r"[^\s]+[ \t]+[^\s]+[ \t]+)"
)
_MYSQL_PASSWORD_SHORT_OPTION_COMMANDS = frozenset(
    {
        "mariadb",
        "mariadb-access",
        "mariadb-admin",
        "mariadb-backup",
        "mariadb-binlog",
        "mariadb-check",
        "mariadb-dump",
        "mariadb-hotcopy",
        "mariadb-import",
        "mariadb-show",
        "mariadb-slap",
        "mysql",
        "mysqladmin",
        "mysqlbinlog",
        "mysqlcheck",
        "mysqldump",
        "mysqlimport",
        "mysqlpump",
        "mysqlsh",
        "mysqlshow",
        "mysqlslap",
        "mysqltest",
    }
)
_PASSWORD_SHORT_OPTION_COMMANDS = _MYSQL_PASSWORD_SHORT_OPTION_COMMANDS | frozenset(
    {"mongo", "mongosh", "sshpass"}
)
# ``-p`` is only relaxed for the leading options of these commands, where its
# meaning is a port or a parents flag.  Positional arguments (a remote command,
# a subcommand, a file operand) and every other command stay fail-closed.
_SAFE_SHORT_P_OPTION_COMMANDS = frozenset({"mkdir", "psql", "ssh"})
_USER_CREDENTIAL_OPTION_PREFIX = re.compile(r"(?i)(?P<prefix>(?<!\w)(?:-u|--user)(?:=|\s+))")
_DOCKER_SPACE_ASSIGNMENT_PREFIX = re.compile(
    rf"(?i)(?P<prefix>(?<!\w)(?:ENV|ARG)\s+)"
    rf"(?P<name>{_ASSIGNMENT_NAME})\s+"
)
# `.netrc`, `.pgpass`-style and CLI credential forms separate the name from the
# value with whitespace instead of `=` or `:`.  Keep this deliberately narrow --
# an explicit credential keyword, and a single quoted or unquoted value -- so
# ordinary prose containing the word "password" elsewhere is not masked.
_SPACE_SEPARATED_SECRET = re.compile(
    r"(?i)(?P<prefix>(?:^(?:[ +\-])?[ \t]*|(?<=[;|&])[ \t]*)"
    r"(?P<name>password|passwd|passphrase|secret|token|api[_-]?key)[ \t]+)"
    r"(?!==|!=|<=|>=|=>)"
    r"(?P<value>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|[^\s=:,;)\]}#]+)"
)
_HUNK_HEADER_FULL = re.compile(r"^(?P<prefix>@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@)(?P<context>.*)$")
_PROMPT_CONTROL_TAG = re.compile(
    r"(?i)<\s*/?\s*(?:file|review_validation_feedback|review_schema_feedback|"
    r"review_semantic_verification)(?=[\s>])"
)
_CAMEL_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")
_NON_NAME_CHARACTERS = re.compile(r"[^a-z0-9]+")
_SAFE_GENERIC_VALUES = re.compile(
    r"(?i)^[\"']?(?:true|false|none|null|nil|undefined|yes|no|on|off|0|1)[\"']?$"
)
_SAFE_GENERIC_CONTROL_FLOW = re.compile(
    r"(?ix)^\s*"
    r"(?:"
    r"(?:true|false|none|null|nil|undefined|yes|no|on|off|0|1)"
    r"|\"(?:true|false|none|null|nil|undefined|yes|no|on|off|0|1)\""
    r"|'(?:true|false|none|null|nil|undefined|yes|no|on|off|0|1)'"
    r")\s*"
    r"(?:(?:;|&&|\|\|)\s*[A-Za-z_][A-Za-z0-9_.]*\(\s*\)\s*)*$"
)
_BLANK_STRING_VALUE = re.compile(r"(?P<quote>[\"'])(?:[^\S\r\n]|\\[tnrvf])*(?P=quote)")
_NON_SECRET_SCALAR_VALUE = re.compile(r"(?:true|false|null|undefined|True|False|None)\b")
_DATA_SCALAR_VALUE = re.compile(r"(?:true|false|null)\b")
_CODE_REFERENCE_VALUE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*")
_PYTHON_SUBSCRIPT_KEY = re.compile(r"\[\s*(?P<literal>'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\")\s*\]")
_PYTHON_SUBSCRIPT_VALUE = re.compile(
    r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*" + rf"(?:{_PYTHON_SUBSCRIPT_KEY.pattern})+"
)
_REFERENCE_SOURCE_SUFFIXES = frozenset(
    {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".vue", ".svelte", ".py", ".pyi"}
)
_SENSITIVE_PATH_VALUE = re.compile(
    r"(?i)(?:password|passwd|secret|token|credential|authorization|private[_-]?key|"
    r"api[_-]?key|access[_-]?(?:key|token))[=:][^/\\\s]+"
)
_PATH_USERINFO = re.compile(r"(?i)(?:^|[/\\])[^/\\\s:@]*:[^/\\\s@]+@")
_YAML_BLOCK_VALUE = re.compile(
    r"(?ix)^(?:(?:![^\s]+|&[^\s]+)\s+)*(?:[|>](?:[+-]?[1-9])?[+-]?)"
    r"(?:\s+\#.*)?$"
)
_YAML_TAG_OR_ANCHOR_ONLY = re.compile(
    r"(?ix)^(?:![^\s]+|&[^\s]+)(?:\s+(?:![^\s]+|&[^\s]+))*"
    r"(?:\s+\#.*)?$"
)
_FRONTEND_EXPRESSION_SUFFIXES = frozenset(
    {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".vue", ".svelte"}
)
_FRONTEND_IDENTIFIER = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_FRONTEND_INTEGER = re.compile(r"[0-9]+")
_FRONTEND_TAIL_SEPARATORS = frozenset({",", ";"})
_FRONTEND_HIGH_CONFIDENCE_PATTERNS = (
    _BEARER_TOKEN,
    _BASIC_TOKEN,
    _AUTH_SCHEME_TOKEN,
    _URL_CREDENTIAL,
    _PEM_BEGIN,
    _PEM_END,
    *_COMMON_SECRET_TOKENS,
)


def _frontend_expression_tokens(value: str) -> list[tuple[str, str]] | None:
    """Tokenize only the string-free JS/TS expression subset used as a whitelist."""

    tokens: list[tuple[str, str]] = []
    index = 0
    while index < len(value):
        character = value[index]
        if character in " \t":
            index += 1
            continue
        identifier = _FRONTEND_IDENTIFIER.match(value, index)
        if identifier is not None:
            tokens.append(("identifier", identifier.group(0)))
            index = identifier.end()
            continue
        if "0" <= character <= "9":
            integer = _FRONTEND_INTEGER.match(value, index)
            if integer is None:
                return None
            if integer.group(0) not in {"0", "1"}:
                return None
            tokens.append(("integer", integer.group(0)))
            index = integer.end()
            continue
        matched_operator = next(
            (operator for operator in ("||", "&&", "??") if value.startswith(operator, index)),
            None,
        )
        if matched_operator is not None:
            tokens.append(("operator", matched_operator))
            index += len(matched_operator)
            continue
        if character in "+-":
            tokens.append(("operator", character))
            index += 1
            continue
        if character == "=":
            if value[index + 1 : index + 2] in {"=", ">"}:
                return None
            tokens.append(("operator", "="))
            index += 1
            continue
        if character in "(),;.":
            kind = "dot" if character == "." else character
            tokens.append((kind, character))
            index += 1
            continue
        return None
    return tokens


class _FrontendExpressionParser:
    """Validate the allowed expression grammar without executing or evaluating it."""

    __slots__ = ("_index", "_tokens")

    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._index = 0

    def _current(self) -> tuple[str, str] | None:
        if self._index >= len(self._tokens):
            return None
        return self._tokens[self._index]

    def _advance(self) -> None:
        self._index += 1

    def parse(self) -> bool:
        if not self._parse_assignment():
            return False
        current = self._current()
        if current is None:
            return True
        if current[0] not in _FRONTEND_TAIL_SEPARATORS:
            return False
        self._advance()
        return self._current() is None

    def _parse_assignment(self) -> bool:
        ok, is_lvalue = self._parse_logical()
        if not ok:
            return False
        if self._current() == ("operator", "="):
            if not is_lvalue:
                return False
            self._advance()
            return self._parse_assignment()
        return True

    def _parse_logical(self) -> tuple[bool, bool]:
        ok, is_lvalue = self._parse_additive()
        if not ok:
            return False, False
        while self._current() in {
            ("operator", "||"),
            ("operator", "&&"),
            ("operator", "??"),
        }:
            self._advance()
            ok, _ = self._parse_additive()
            if not ok:
                return False, False
            is_lvalue = False
        return True, is_lvalue

    def _parse_additive(self) -> tuple[bool, bool]:
        ok, is_lvalue = self._parse_operand()
        if not ok:
            return False, False
        while self._current() in {("operator", "+"), ("operator", "-")}:
            self._advance()
            ok, _ = self._parse_operand()
            if not ok:
                return False, False
            is_lvalue = False
        return True, is_lvalue

    def _parse_operand(self) -> tuple[bool, bool]:
        current = self._current()
        if current is None:
            return False, False
        if current[0] == "operator" and current[1] in {"+", "-"}:
            self._advance()
            if self._current() != ("integer", "1"):
                return False, False
            self._advance()
            return True, False
        return self._parse_primary()

    def _parse_primary(self) -> tuple[bool, bool]:
        current = self._current()
        if current is None:
            return False, False
        kind, _ = current
        if kind == "integer":
            self._advance()
            return True, False
        if kind == "identifier":
            self._advance()
            while self._current() == ("dot", "."):
                self._advance()
                following = self._current()
                if following is None or following[0] != "identifier":
                    return False, False
                self._advance()
            return True, True
        if kind == "(":
            self._advance()
            if not self._parse_assignment():
                return False, False
            if self._current() != (")", ")"):
                return False, False
            self._advance()
            return True, False
        return False, False


def _is_safe_frontend_expression(value: str) -> bool:
    """Return True only for a complete string-free JS/TS expression whitelist match."""

    if not value:
        return False
    if any(character in value for character in "\"'`{}[]"):
        return False
    if "$(" in value or "${" in value:
        return False
    if any(pattern.search(value) is not None for pattern in _FRONTEND_HIGH_CONFIDENCE_PATTERNS):
        return False
    tokens = _frontend_expression_tokens(value)
    if not tokens:
        return False
    return _FrontendExpressionParser(tokens).parse()


_SHORT_OPTION_MARKER_PREFIX = "\x00ai-reviewer-short-p:"


@dataclass(frozen=True)
class _PythonStringSpan:
    """A complete single-line Python string literal and its unquoted content."""

    start: int
    end: int
    content_start: int
    content_end: int


@dataclass
class _PythonFrame:
    """State for one open Python delimiter in the current diff stream."""

    opening: str
    password_command: bool = False
    container_cli: bool = False
    pending_password_argument: bool = False


_PYTHON_PASSWORD_OPTION_END = re.compile(r"(?<![\w-])-p(?:[ \t]+|=)?$")
_PYTHON_FRAME_CLOSING = {")": "(", "]": "[", "}": "{"}


def _python_record_command_words(frame: _PythonFrame, content: str) -> None:
    """Record password-command words from one complete string literal."""

    for raw_word in re.findall(r"\S+", content):
        command = raw_word.rsplit("/", 1)[-1].lower().strip("`")
        if command in _PASSWORD_SHORT_OPTION_COMMANDS:
            frame.password_command = True
        elif command in {"docker", "podman"}:
            frame.container_cli = True
        elif command == "login" and frame.container_cli:
            frame.password_command = True


def _python_connected_string_spans(
    line: str,
    spans: tuple[_PythonStringSpan, ...],
    start: _PythonStringSpan,
    *,
    first_gap: str,
    later_gap: str,
) -> tuple[_PythonStringSpan, ...]:
    """Return a string literal and the literals directly concatenated after it."""

    selected = [start]
    for candidate in spans:
        if candidate.start < selected[-1].end:
            continue
        gap_pattern = first_gap if len(selected) == 1 else later_gap
        if re.fullmatch(gap_pattern, line[selected[-1].end : candidate.start]) is None:
            break
        selected.append(candidate)
    return tuple(selected)


def _python_single_line_string_spans(line: str) -> tuple[_PythonStringSpan, ...]:
    """Locate complete single-line Python strings, excluding triple-quoted forms.

    ``tokenize`` already understands string prefixes, escapes and f-string
    tokens.  A line with an unterminated string therefore yields only the
    complete literals that precede the error; candidates outside those spans
    keep the existing fail-closed behavior.
    """

    tokens: list[tokenize.TokenInfo] = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(line).readline):
            tokens.append(token)
    except (tokenize.TokenError, IndentationError):
        pass

    spans: list[_PythonStringSpan] = []
    fstring_starts: list[tuple[int, int, int, bool]] = []
    for token in tokens:
        if token.type == tokenize.STRING:
            prefix = re.match(r"(?i)[rubf]*", token.string)
            if prefix is None or token.start[0] != 1 or token.end[0] != 1:
                continue
            prefix_length = prefix.end()
            quote = token.string[prefix_length:]
            if not quote or quote[0] not in {'"', "'"} or quote.startswith(quote[0] * 3):
                continue
            content_start = token.start[1] + prefix_length + 1
            content_end = token.end[1] - 1
            if content_end >= content_start:
                spans.append(
                    _PythonStringSpan(
                        start=token.start[1],
                        end=token.end[1],
                        content_start=content_start,
                        content_end=content_end,
                    )
                )
        elif token.type == tokenize.FSTRING_START:
            prefix = re.match(r"(?i)[rubf]*", token.string)
            if prefix is None or token.start[0] != 1:
                continue
            quote = token.string[prefix.end() :]
            triple = bool(quote) and quote.startswith(quote[0] * 3)
            fstring_starts.append((token.start[1], token.end[1], token.start[0], triple))
        elif token.type == tokenize.FSTRING_END and fstring_starts:
            start, content_start, start_row, triple = fstring_starts.pop()
            if not triple and start_row == 1 and token.end[0] == 1:
                spans.append(
                    _PythonStringSpan(
                        start=start,
                        end=token.end[1],
                        content_start=content_start,
                        content_end=token.start[1],
                    )
                )
    return tuple(sorted(spans, key=lambda span: (span.start, span.end)))


def _python_string_containing_start(
    spans: tuple[_PythonStringSpan, ...], start: int
) -> _PythonStringSpan | None:
    """Return the narrowest complete string span containing ``start``."""

    containing = [span for span in spans if span.content_start <= start < span.content_end]
    if not containing:
        return None
    return min(containing, key=lambda span: span.content_end - span.content_start)


def _python_string_has_password_short_option(
    line: str, span: _PythonStringSpan, start: int
) -> bool:
    """Classify a short option by the shell command embedded in one string."""

    raw_content = line[span.content_start : span.content_end]
    relative_start = start - span.content_start
    if relative_start < 0 or relative_start >= len(raw_content):
        return False
    # A leading space makes the parser treat the literal's first character as
    # content instead of a diff-prefix marker, even when it is ``-`` or ``+``.
    content = " " + raw_content
    relative_start += 1
    return relative_start in _password_short_option_starts(content, (relative_start,))


def _python_argument_command_context(
    line: str,
    spans: tuple[_PythonStringSpan, ...],
    target: _PythonStringSpan,
) -> bool:
    """Return whether preceding strings in the same argument list name a command."""

    stack: list[tuple[str, int]] = []
    span_index = 0
    index = 0
    while index < target.start:
        while span_index < len(spans) and spans[span_index].end <= index:
            span_index += 1
        if span_index < len(spans):
            span = spans[span_index]
            if span.start <= index < span.end:
                index = span.end
                continue
        character = line[index]
        if character == "#":
            return False
        if character in "([{":
            stack.append((character, index))
        elif character in ")]}" and stack:
            stack.pop()
        index += 1

    if not stack or stack[-1][0] == "{":
        return False
    frame_start = stack[-1][1]
    words = [
        word
        for span in spans
        if span.start >= frame_start and span.end <= target.start
        for word in re.findall(r"\S+", line[span.content_start : span.content_end])
    ]
    return bool(words) and bool(_password_command_positions(words))


def _password_command_positions(segment: list[str]) -> frozenset[int]:
    """Return credential-command positions before short password options."""

    words = [
        (position, word)
        for position, word in enumerate(segment)
        if not (word.startswith(_SHORT_OPTION_MARKER_PREFIX) and word.endswith("\x00"))
    ]
    positions: set[int] = set()
    for index, (position, word) in enumerate(words):
        command = word.rsplit("/", 1)[-1].lower().strip("`")
        if command in _PASSWORD_SHORT_OPTION_COMMANDS:
            positions.add(position)
            continue
        if command not in {"docker", "podman"}:
            continue
        if any(candidate.lower() == "login" for _, candidate in words[index + 1 :]):
            positions.add(position)
    return frozenset(positions)


def _literal_safe_short_p_line(source: str) -> bool:
    """Return True only for an unambiguous literal mkdir/ssh/psql leading ``-p``.

    This decides whether a line whose only rewrite came from short ``-p``
    masking may skip the fail-closed backslash continuation.  Dynamic syntax,
    quoting, multi-command lines and any option before ``-p`` are uncertain and
    keep the continuation.
    """

    trimmed = _without_line_continuation_tail(source)
    if any(character in trimmed for character in "`$\"'\\"):
        return False
    if any(separator in trimmed for separator in (";", "|", "&")):
        return False
    tokens = list(re.finditer(r"\S+", trimmed))
    if len(tokens) < 2 or tokens[0].group(0) not in _SAFE_SHORT_P_OPTION_COMMANDS:
        return False
    first_option = tokens[1].start()
    candidates = [
        *(_SHORT_PASSWORD_OPTION_PREFIX.finditer(trimmed)),
        *(_ATTACHED_SHORT_PASSWORD_OPTION.finditer(trimmed)),
    ]
    if not candidates:
        return False
    return all(match.start() == first_option for match in candidates)


# Only whole-word heredoc declarations are parsed.  Concatenated forms such as
# ``<<'END'X`` or ``<<E'ND'`` would need full quote removal, so they fail closed.
_HEREDOC_DELIMITER = re.compile(
    r"<<(?:-(?P<dash>[A-Za-z0-9_]+)"
    r"|'(?P<single>[A-Za-z0-9_]+)'"
    r'|"(?P<double>[A-Za-z0-9_]+)"'
    r"|(?P<bare>[A-Za-z0-9_]+))"
)


def _heredoc_delimiters(
    source: str,
) -> tuple[list[tuple[str, bool]], int] | None:
    """Parse the supported whole-word heredoc declarations from one line.

    Returns the ``(delimiter, strip_tabs)`` pairs in declaration order and the
    end offset of the last declaration, an empty list with offset ``0`` when the
    line declares no heredoc, or ``None`` for every other form.  Callers must
    fail closed on ``None`` rather than guess a delimiter.
    """

    delimiters: list[tuple[str, bool]] = []
    last_end = 0
    index = 0
    quote: str | None = None
    while index < len(source):
        character = source[index]
        if quote is not None:
            if quote in {'"', "`"} and character == "\\":
                index += 2
                continue
            if character == quote:
                quote = None
            index += 1
            continue
        if character == "\\":
            index += 2
            continue
        if character in {'"', "'", "`"}:
            quote = character
            index += 1
            continue
        if character == "#" and (index == 0 or source[index - 1] in " \t;|&("):
            break
        if not source.startswith("<<", index):
            index += 1
            continue
        if source.startswith("<<<", index):
            # Another herestring is not a heredoc construct.
            index += 3
            continue
        match = _HEREDOC_DELIMITER.match(source, index)
        if match is None:
            return None
        end = match.end()
        if end < len(source) and not (source[end].isspace() or source[end] in ";|&<>)"):
            # A concatenated or escaped delimiter word needs full quote removal.
            return None
        quoted = match.group("single") or match.group("double")
        dashes = match.group("dash")
        delimiter = quoted or dashes or match.group("bare")
        delimiters.append((delimiter, dashes is not None))
        index = end
        last_end = end
    return delimiters, last_end


def _without_line_continuation_tail(value: str) -> str:
    """Remove one trailing shell line-continuation backslash before parsing."""

    trimmed = value.rstrip(" \t")
    slash_count = len(trimmed) - len(trimmed.rstrip("\\"))
    if slash_count % 2 == 0:
        return value
    return trimmed[:-1]


def _password_short_option_starts(
    line: str,
    candidate_starts: tuple[int, ...],
) -> frozenset[int]:
    """Classify every short ``-p`` candidate with one shell parse per line."""

    if not candidate_starts:
        return frozenset()
    if "\x00" in line:
        # NUL is not valid shell source.  Treat every candidate as sensitive
        # rather than allowing input to impersonate the internal markers.
        return frozenset(candidate_starts)

    offset = 1 if line[:1] in {"+", "-", " "} else 0
    source = line[offset:]
    adjusted_starts = tuple(start - offset for start in candidate_starts)
    if any(start < 0 or start > len(source) for start in adjusted_starts):
        return frozenset(candidate_starts)

    marked_parts: list[str] = []
    cursor = 0
    for ordinal, start in enumerate(adjusted_starts):
        marked_parts.append(source[cursor:start])
        marked_parts.append(f" {_SHORT_OPTION_MARKER_PREFIX}{ordinal}\x00 ")
        cursor = start
    marked_parts.append(source[cursor:])

    lexer = shlex.shlex("".join(marked_parts), posix=True, punctuation_chars=";&|()")
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError:
        # Preserve fail-closed behavior for malformed or incomplete shell
        # syntax where candidate ownership cannot be determined.
        return frozenset(candidate_starts)

    password_starts: set[int] = set()
    recognized_ordinals: set[int] = set()
    segment: list[str] = []

    def classify_segment() -> None:
        password_command_positions = _password_command_positions(segment)
        for position, token in enumerate(segment):
            if not (token.startswith(_SHORT_OPTION_MARKER_PREFIX) and token.endswith("\x00")):
                continue
            ordinal_text = token[len(_SHORT_OPTION_MARKER_PREFIX) : -1]
            if not ordinal_text.isdigit():
                continue
            ordinal = int(ordinal_text)
            if ordinal >= len(candidate_starts):
                continue
            recognized_ordinals.add(ordinal)
            if any(command_position < position for command_position in password_command_positions):
                password_starts.add(candidate_starts[ordinal])

    for token in tokens:
        if (
            token in {":", "="}
            or token.endswith(":")
            or (token and all(character in ";&|()" for character in token))
        ):
            classify_segment()
            segment = []
        else:
            segment.append(token)
    classify_segment()

    # Markers hidden inside a quoted token cannot be mapped safely.  Retain the
    # previous prefix-parser behavior by redacting those candidates fail-closed.
    password_starts.update(
        candidate_starts[ordinal]
        for ordinal in range(len(candidate_starts))
        if ordinal not in recognized_ordinals
    )
    return frozenset(password_starts)


def _normalize_assignment_name(name: str) -> str:
    camel_separated = _CAMEL_BOUNDARY.sub(r"\1_\2", name)
    return _NON_NAME_CHARACTERS.sub("_", camel_separated.lower()).strip("_")


def _is_safe_sensitive_metadata_name(normalized: str) -> bool:
    return any(
        normalized == suffix or normalized.endswith("_" + suffix)
        for suffix in _SAFE_SENSITIVE_METADATA_SUFFIXES
    )


def _is_sensitive_assignment_name(name: str) -> bool:
    normalized = _normalize_assignment_name(name)
    if not normalized or _is_safe_sensitive_metadata_name(normalized):
        return False
    tokens = set(normalized.split("_"))
    if tokens & _SENSITIVE_NAME_TOKENS:
        return True
    if any(required_tokens <= tokens for required_tokens in _SENSITIVE_NAME_TOKEN_COMBINATIONS):
        return True
    for compound in _SENSITIVE_NAME_SUBSTRINGS:
        if compound in normalized:
            return True
    # Fused credential names are meaningful at the end of an identifier, for
    # example `mytoken`, `pass-word` and `apikey2`.  A free substring search
    # would also classify unrelated words such as `tokenizer` and `secretary`.
    collapsed = normalized.replace("_", "")
    return (
        _SENSITIVE_FUSED_NAME_END.search(collapsed) is not None
        or _SENSITIVE_FUSED_PASS_END.search(collapsed) is not None
    )


def _is_sensitive_json_key(raw_key: str) -> bool:
    try:
        key = json.loads(f'"{raw_key}"')
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(key, str) and _is_sensitive_assignment_name(key)


def _is_localization_catalog(path: PurePosixPath) -> bool:
    locale = _LOCALE_FILE_STEM.fullmatch(path.stem)
    return (
        path.suffix.lower() == ".json"
        and any(part.lower() in _LOCALIZATION_DIRECTORIES for part in path.parts[:-1])
        and locale is not None
        and locale.group("language").lower() in _ISO_639_1_LANGUAGE_CODES
    )


def _is_generic_sensitive_name(name: str) -> bool:
    return _normalize_assignment_name(name) in _GENERIC_SENSITIVE_NAMES


def _is_safe_generic_value(value: str) -> bool:
    return _SAFE_GENERIC_VALUES.fullmatch(value.strip()) is not None


def _is_shell_parameter_assignment(match: re.Match[str]) -> bool:
    """Do not treat the ``NAME`` inside ``${NAME:-default}`` as a key."""
    start = match.start("name")
    return start >= 2 and match.string[start - 2 : start] == "${"


def redact_source(path: str, source: str) -> str:
    """将整份源码投影为单侧 Diff，复用跨行脱敏后再恢复原行号。"""
    lines = source.splitlines(keepends=True)
    projected = f"@@ -0,0 +1,{len(lines)} @@\n" + "".join("+" + line for line in lines)
    redacted, _ = _redact_secrets(projected, path=PurePosixPath(path), max_line_chars=20_000)
    output = redacted.splitlines(keepends=True)[1:]
    if len(output) != len(lines) or any(not line.startswith("+") for line in output):
        raise ValueError("source redaction changed line mapping")
    return "".join(line[1:] for line in output)


def _python_value_span(value: str) -> tuple[int, int] | None:
    """定位完整单行表达式及注释边界，不把其后分隔符并入秘密值。"""
    end = None
    comment = len(value)
    delimiters: list[str] = []
    closing = {"(": ")", "[": "]", "{": "}"}
    try:
        for token in tokenize.generate_tokens(io.StringIO(value).readline):
            if token.type == tokenize.COMMENT:
                comment = token.start[1]
                break
            if end is not None or token.type != tokenize.OP:
                continue
            if not delimiters and token.string in {",", ")", "]", "}"}:
                end = token.start[1]
            elif token.string in closing:
                delimiters.append(closing[token.string])
            elif delimiters and token.string == delimiters[-1]:
                delimiters.pop()
    except (tokenize.TokenError, IndentationError):
        if end is None:
            return None
    if end is None:
        end = comment
    try:
        ast.parse(value[:end].strip(), mode="eval")
    except (SyntaxError, RecursionError, MemoryError):
        # 预算内表达式仍可能超出 AST 深度；交回原有完整遮盖路径。
        return None
    return end, comment


_DELIMITER_PAIRS = {"(": ")", "[": "]", "{": "}"}
_CLOSING_DELIMITERS = frozenset(_DELIMITER_PAIRS.values())


def _unmatched_trailing_closers(value: str) -> str:
    """只返回 ``value`` 内没有对应开括号的尾部闭合符。

    ``mask_assignment_value`` 用它保留外层调用/字典/列表的闭合符，同时丢弃
    属于秘密值本身的闭合符，例如 ``create_master(...)`` 的尾部 ``)``。
    字符串与转义内的括号不参与配对；结构无法可靠判断时返回空后缀，整值继续
    遮盖，避免泄漏任何值字符。
    """
    if not value or "\n" in value or "\r" in value:
        return ""
    stack: list[str] = []
    closers: list[tuple[int, str, bool]] = []
    quote: str | None = None
    escaped = False
    for index, character in enumerate(value):
        if escaped:
            escaped = False
            continue
        if quote is not None:
            if character == "\\":
                escaped = True
            elif character == quote:
                quote = None
            continue
        if character == "\\":
            escaped = True
            continue
        if character in {'"', "'"}:
            quote = character
            continue
        if character in _DELIMITER_PAIRS:
            stack.append(_DELIMITER_PAIRS[character])
            continue
        if character in _CLOSING_DELIMITERS:
            matched = bool(stack) and stack[-1] == character
            closers.append((index, character, matched))
            if matched:
                stack.pop()
    if quote is not None or escaped:
        return ""
    trailing = re.search(r"([)\]}]+)[ \t]*$", value)
    if trailing is None:
        return ""
    start = trailing.start(1)
    return "".join(
        character for index, character, matched in closers if index >= start and not matched
    )


def _line_ending(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith(("\n", "\r")):
        return line[:-1], line[-1]
    return line, ""


def _project_diff_stream(diff: str, stream: str) -> tuple[str, frozenset[int]]:
    """Keep one unified-diff stream while preserving line positions and state.

    The returned line indices identify synthetic placeholders so the redactor
    can distinguish them from real hunk headers.
    """

    output: list[str] = []
    placeholder_lines: set[int] = set()
    in_hunk = False
    for line_index, raw_line in enumerate(diff.splitlines(keepends=True)):
        body, ending = _line_ending(raw_line)
        if body.startswith("diff --git "):
            in_hunk = False
        if _HUNK_HEADER.match(body):
            in_hunk = True
            output.append(raw_line)
            continue
        line_stream = (
            body[:1]
            if body[:1] in {"+", "-"} and (in_hunk or not body.startswith(("+++ ", "--- ")))
            else None
        )
        if line_stream is not None and line_stream != stream:
            # A hunk header is the existing state-preserving boundary in the
            # single-stream redactor.  Use one as a positional placeholder so
            # the opposite stream cannot close or reset this stream's state.
            output.append("@@ -0,0 +0,0 @@" + ending)
            placeholder_lines.add(line_index)
        else:
            output.append(raw_line)
    return "".join(output), frozenset(placeholder_lines)


def _redact_secrets(
    diff: str,
    *,
    path: PurePosixPath | None = None,
    max_line_chars: int | None = None,
) -> tuple[str, bool]:
    """Redact old and new sides independently when a patch contains both."""

    in_hunk = False
    streams: set[str] = set()
    original_lines = diff.splitlines(keepends=True)
    for raw_line in original_lines:
        body, _ = _line_ending(raw_line)
        if body.startswith("diff --git "):
            in_hunk = False
        if _HUNK_HEADER.match(body):
            in_hunk = True
            continue
        if body[:1] in {"+", "-"} and (in_hunk or not body.startswith(("+++ ", "--- "))):
            streams.add(body[0])

    if streams != {"+", "-"}:
        return _redact_secrets_single_stream(
            diff,
            path=path,
            max_line_chars=max_line_chars,
        )

    old_projected, old_placeholders = _project_diff_stream(diff, "-")
    old_text, old_redacted = _redact_secrets_single_stream(
        old_projected,
        path=path,
        max_line_chars=max_line_chars,
        placeholder_lines=old_placeholders,
    )
    new_projected, new_placeholders = _project_diff_stream(diff, "+")
    new_text, new_redacted = _redact_secrets_single_stream(
        new_projected,
        path=path,
        max_line_chars=max_line_chars,
        placeholder_lines=new_placeholders,
    )
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    if len(old_lines) != len(original_lines) or len(new_lines) != len(original_lines):
        raise RuntimeError("diff stream redaction changed the line count")

    output: list[str] = []
    in_hunk = False
    for original, old_line, new_line in zip(original_lines, old_lines, new_lines, strict=True):
        body, ending = _line_ending(original)
        if body.startswith("diff --git "):
            in_hunk = False
        if _HUNK_HEADER.match(body):
            in_hunk = True
        line_stream = (
            body[:1]
            if body[:1] in {"+", "-"} and (in_hunk or not body.startswith(("+++ ", "--- ")))
            else None
        )
        if line_stream == "+":
            output.append(new_line)
        elif line_stream == "-":
            output.append(old_line)
        elif old_line == new_line:
            output.append(old_line)
        elif "[REDACTED" in old_line and "[REDACTED" not in new_line:
            output.append(old_line)
        elif "[REDACTED" in new_line and "[REDACTED" not in old_line:
            output.append(new_line)
        elif "[REDACTED" in old_line or "[REDACTED" in new_line:
            prefix = body[:1] if body[:1] == " " else ""
            output.append(prefix + "[REDACTED]" + ending)
        else:
            output.append(old_line)
    return "".join(output), old_redacted or new_redacted


def _redact_secrets_single_stream(
    diff: str,
    *,
    path: PurePosixPath | None = None,
    max_line_chars: int | None = None,
    placeholder_lines: frozenset[int] = frozenset(),
) -> tuple[str, bool]:
    redacted = False
    localization_catalog = path is not None and _is_localization_catalog(path)
    source_code = path is not None and path.suffix.lower() in _SOURCE_CODE_SUFFIXES
    python_source = path is not None and path.suffix.lower() == ".py"
    frontend_expressions = path is not None and path.suffix.lower() in _FRONTEND_EXPRESSION_SUFFIXES
    triple_quote: str | None = None
    pem_active = False
    continuation_kind: str | None = None
    continuation_quote: str | None = None
    continuation_delimiters: tuple[str, ...] = ()
    continuation_indent = 0
    continuation_stream: str | None = None
    in_hunk = False
    xml_secret_tag: str | None = None
    xml_secret_literals: tuple[str, ...] = ()
    xml_stream: str | None = None
    triple_literals: tuple[str, ...] = ()
    triple_stream: str | None = None
    pem_literals: tuple[str, ...] = ()
    pem_stream: str | None = None
    line_stream: str | None = None
    oversized_streams: set[str] = set()
    heredoc_pending: tuple[tuple[str, bool], ...] = ()
    heredoc_delimiters: tuple[tuple[str, bool], ...] = ()
    heredoc_fail_closed = False
    heredoc_delay = False
    heredoc_stream: str | None = None
    python_frames: list[_PythonFrame] = []

    def source_body(body: str) -> str:
        return body[1:] if body[:1] in {"+", "-", " "} else body

    def mask_body(body: str, marker: str = "[REDACTED]") -> str:
        return line_prefix(body) + marker

    def process_python_line(body: str) -> str:
        """Track Python argument frames and mask a pending string argument."""

        nonlocal redacted
        if not python_source:
            return body

        spans = _python_single_line_string_spans(body)
        pending_frames = [frame for frame in python_frames if frame.pending_password_argument]
        pending_replacements: list[tuple[int, int, str]] = []
        pending_starts: set[int] = set()
        last_pending_span: _PythonStringSpan | None = None
        if pending_frames and spans:
            first_span = spans[0]
            source_offset = 1 if body[:1] in {"+", "-", " "} else 0
            if re.fullmatch(r"[\s,+\-]*", body[source_offset : first_span.start]) is not None:
                connected = _python_connected_string_spans(
                    body,
                    spans,
                    first_span,
                    first_gap=r"[\s+]*",
                    later_gap=r"[\s+]*",
                )
                for span in connected:
                    value = body[span.content_start : span.content_end]
                    if not value or re.fullmatch(_SHELL_PARAMETER_REFERENCE, value) is not None:
                        continue
                    pending_replacements.append(
                        (span.content_start, span.content_end, "[REDACTED]")
                    )
                    pending_starts.add(span.start)
                    last_pending_span = span
                    redacted = True
        for frame in pending_frames:
            frame.pending_password_argument = False

        span_index = 0
        index = 0
        while index < len(body):
            if span_index < len(spans) and spans[span_index].start < index:
                span_index += 1
                continue
            if span_index < len(spans) and spans[span_index].start == index:
                span = spans[span_index]
                if span.start not in pending_starts and python_frames:
                    _python_record_command_words(
                        python_frames[-1],
                        body[span.content_start : span.content_end],
                    )
                if span.start not in pending_starts:
                    content = body[span.content_start : span.content_end]
                    option = _PYTHON_PASSWORD_OPTION_END.search(content)
                    if option is not None and not option.group(0).endswith("="):
                        option_start = span.content_start + option.start()
                        command_context = (
                            _python_string_has_password_short_option(body, span, option_start)
                            or _python_argument_command_context(body, spans, span)
                            or any(frame.password_command for frame in python_frames)
                        )
                        same_line_strings = _python_connected_string_spans(
                            body,
                            spans,
                            span,
                            first_gap=r"[\s,+]*",
                            later_gap=r"[\s+]*",
                        )
                        remainder = body[span.end :]
                        if (
                            command_context
                            and len(same_line_strings) == 1
                            and re.fullmatch(r"[\s,+\-]*(?:#.*)?", remainder) is not None
                            and python_frames
                        ):
                            python_frames[-1].pending_password_argument = True
                index = span.end
                span_index += 1
                continue

            character = body[index]
            if character == "#":
                break
            if character in "([{":
                python_frames.append(_PythonFrame(opening=character))
            elif character in _PYTHON_FRAME_CLOSING:
                opening = _PYTHON_FRAME_CLOSING[character]
                if python_frames and python_frames[-1].opening == opening:
                    python_frames.pop()
            index += 1

        if (
            last_pending_span is not None
            and python_frames
            and re.fullmatch(r"[\s+\-]*(?:#.*)?", body[last_pending_span.end :]) is not None
        ):
            # A whitespace or ``+`` continuation means the next physical line
            # can still belong to the same concatenated password literal.
            python_frames[-1].pending_password_argument = True

        for start, end, replacement in reversed(pending_replacements):
            body = body[:start] + replacement + body[end:]
        return body

    def shell_command_position(text: str, start: int) -> bool:
        """Return whether a literal is the first word of a shell command."""

        prefix = text[:start]
        if prefix[:1] in {"+", "-", " "}:
            prefix = prefix[1:]
        separators = [prefix.rfind(separator) for separator in (";", "&&", "||", "|")]
        segment = prefix[max(separators, default=-1) + 1 :]
        return not segment.strip()

    def structural_tag_position(text: str, start: int) -> bool:
        """Keep XML tag names intact while masking a known value."""

        if text.rfind("<!--", 0, start) > text.rfind("-->", 0, start):
            return False
        return text.rfind("<", 0, start) > text.rfind(">", 0, start)

    def mask_repeated_literals(
        text: str,
        literals: list[str] | tuple[str, ...],
        *,
        shell_aware: bool = False,
    ) -> str:
        selected = sorted(
            {literal for literal in literals if literal},
            key=lambda literal: (-len(literal), literal),
        )
        if not selected:
            return text
        repeated = re.compile(
            rf"(?<![\w])(?:{'|'.join(re.escape(literal) for literal in selected)})(?![\w])"
        )
        return repeated.sub(
            lambda match: (
                match.group(0)
                if (
                    (shell_aware and shell_command_position(text, match.start()))
                    or structural_tag_position(text, match.start())
                )
                else "[REDACTED]"
            ),
            text,
        )

    def shell_balance(
        value: str,
        *,
        quote: str | None = None,
        delimiters: tuple[str, ...] = (),
        track_quotes: bool = True,
    ) -> tuple[str | None, tuple[str, ...]]:
        stack = list(delimiters)
        closing_for = {"(": ")", "[": "]", "{": "}"}
        index = 0
        while index < len(value):
            character = value[index]
            if quote is not None:
                if quote in {'"', "`"} and character == "\\":
                    index += 2
                    continue
                if character == quote:
                    quote = None
                index += 1
                continue
            if character == "\\":
                index += 2
                continue
            if track_quotes and character in {'"', "'", "`"}:
                quote = character
            elif character in closing_for:
                stack.append(character)
            elif stack and closing_for[stack[-1]] == character:
                stack.pop()
            index += 1
        return quote, tuple(stack)

    def set_shell_continuation(value: str, *, track_quotes: bool = True) -> bool:
        nonlocal continuation_kind, continuation_quote, continuation_delimiters
        nonlocal continuation_stream
        quote, delimiters = shell_balance(value, track_quotes=track_quotes)
        continuation_quote = quote
        continuation_delimiters = delimiters
        if line_stream is not None:
            continuation_stream = line_stream
        if quote is not None:
            continuation_kind = "quote"
            return True
        if delimiters:
            continuation_kind = "delimiter"
            return True
        if value != _without_line_continuation_tail(value):
            continuation_kind = "backslash"
            return True
        continuation_kind = None
        continuation_stream = None
        return False

    def set_assignment_continuation(value: str, prefix: str, indent: int) -> bool:
        nonlocal continuation_kind, continuation_indent, continuation_stream
        if not re.search(r":\s*$", prefix):
            # Track quotes/delimiters anywhere in the value.  A secret can be
            # hidden after an otherwise ordinary prefix (``prefix"`` or
            # ``${TOKEN}"``), so only looking at the first character would
            # allow the following diff line to pass through unchanged.
            return set_shell_continuation(value, track_quotes=True)

        stripped = value.strip()
        if (
            not stripped
            or stripped.startswith("#")
            or re.fullmatch(r"[|>](?:[+-]?[1-9])?[+-]?(?:\s+#.*)?", stripped) is not None
            or _YAML_BLOCK_VALUE.fullmatch(stripped) is not None
            or _YAML_TAG_OR_ANCHOR_ONLY.fullmatch(stripped) is not None
        ):
            continuation_kind = "indent"
            continuation_indent = indent
            if line_stream is not None:
                continuation_stream = line_stream
            return True
        return set_shell_continuation(value, track_quotes=True)

    def is_source_structural_colon(line: str, assignment: re.Match[str]) -> bool:
        """Distinguish source syntax from YAML-style sensitive mappings."""

        if not source_code or ":" not in assignment.group(0) or "=" in assignment.group(0):
            return False
        source_path = cast(PurePosixPath, path)
        source = source_body(line)
        offset = len(line) - len(source)
        start = max(0, assignment.start() - offset)
        prefix_end = (
            assignment.end("prefix") if "prefix" in assignment.re.groupindex else assignment.end()
        )
        end = max(0, prefix_end - offset)
        before = source[:start]
        after = source[end:]
        if after.lstrip().startswith("="):
            # := 是赋值表达式，不能把其冒号当作控制流语句头放行。
            return False
        if source_path.suffix.lower() == ".py" and re.match(r"\s*(?:if|for|while|with)\b", source):
            # 仅把能够独立组成 Python 语句头的冒号视为结构，同行 suite 仍须脱敏。
            try:
                ast.parse(source[:end].strip() + "\n    pass")
            except (SyntaxError, RecursionError, MemoryError):
                # AST 无法确认语句头时不放行，后续继续严格脱敏。
                pass
            else:
                return True
        if not after.strip():
            return (
                re.match(
                    r"\s*(?:for|if|class|def|case|with|while|match|try|except|elif|else)\b",
                    source,
                )
                is not None
            )
        if re.match(r"\s*(?:async\s+)?def\b", source) is None:
            return False
        parameter_tail = re.split(r"[,)]", after, maxsplit=1)[0]
        return "=" not in parameter_tail and "(" in before

    def set_option_continuation(value: str) -> None:
        """Track a secret CLI option whose value continues on later lines."""
        quote, delimiters = shell_balance(value, track_quotes=True)
        if quote is None and not delimiters and value == _without_line_continuation_tail(value):
            return
        # This mutates the shared continuation state only for an actually
        # unterminated shell construct; a later ordinary option cannot clear
        # an already-established secret continuation.
        set_shell_continuation(value, track_quotes=True)

    def collect_heredoc_declarations(source: str) -> None:
        """Collect heredoc declarations until the command head stops continuing.

        A declaration parsed from a masked or redacted line is queued.  A quote,
        delimiter or backslash that opens *after* the declaration delays body
        consumption until it closes; a construct opened before the heredoc (for
        example ``PASSWORD=$(cat <<EOF``) belongs to an outer command and does
        not postpone the body.  Unsupported delimiters fail closed to the
        stream boundary.
        """
        nonlocal heredoc_pending, heredoc_delimiters, heredoc_fail_closed
        nonlocal heredoc_delay, heredoc_stream
        parsed = _heredoc_delimiters(source)
        if parsed is None:
            heredoc_pending = ()
            heredoc_delimiters = ()
            heredoc_fail_closed = True
        elif parsed[0]:
            declarations, last_end = parsed
            heredoc_pending = (*heredoc_pending, *declarations)
            suffix = source[last_end:]
            quote, delimiters = shell_balance(suffix)
            heredoc_delay = (
                quote is not None
                or bool(delimiters)
                or suffix != _without_line_continuation_tail(suffix)
            )
        else:
            return
        if heredoc_stream is None and line_stream is not None:
            heredoc_stream = line_stream

    def advance_shell_continuation(source: str) -> None:
        nonlocal continuation_kind, continuation_quote, continuation_delimiters
        nonlocal continuation_stream
        quote, delimiters = shell_balance(
            source,
            quote=continuation_quote,
            delimiters=continuation_delimiters,
        )
        continuation_quote = quote
        continuation_delimiters = delimiters
        if quote is not None:
            continuation_kind = "quote"
        elif delimiters:
            continuation_kind = "delimiter"
        elif source != _without_line_continuation_tail(source):
            continuation_kind = "backslash"
        else:
            continuation_kind = None
            continuation_stream = None

    def is_non_secret_assignment(match: re.Match[str], *, value_group: str | None = None) -> bool:
        """只保留明确的空值、类型值和源码引用，仍检查同行的其他秘密。"""
        start = match.start(value_group) if value_group else match.end()
        value = match.string[start:]
        candidate = _BLANK_STRING_VALUE.match(value)
        reference_source = path is not None and path.suffix.lower() in _REFERENCE_SOURCE_SUFFIXES
        if candidate is None and reference_source:
            candidate = _NON_SECRET_SCALAR_VALUE.match(value)
        if (
            candidate is None
            and path is not None
            and path.suffix.lower() in {".json", ".yaml", ".yml"}
        ):
            candidate = _DATA_SCALAR_VALUE.match(value)
        if candidate is None and reference_source:
            before = source_body(match.string[: match.start()]).strip()
            # Shell/config 示例不能因扩展名为源码就把裸密码当作变量。
            if (
                not before
                or re.fullmatch(r"(?:export\s+)?(?:const|let|var)", before)
                or before.endswith(("{", "(", ","))
            ):
                candidate = _CODE_REFERENCE_VALUE.match(value)
        if candidate is None:
            return False
        suffix = value[candidate.end() :].lstrip(" \t")
        # 拼接、默认值、未闭合表达式和任意命令尾部仍走原有完整脱敏。
        return not suffix or suffix.startswith((",", "}", "]", ")")) or suffix == ";"

    def is_safe_frontend_assignment(text: str, assignment: re.Match[str]) -> bool:
        if not frontend_expressions:
            return False
        if "//" in text or "/*" in text:
            return False
        start = (
            assignment.start("value") if "value" in assignment.re.groupindex else assignment.end()
        )
        return _is_safe_frontend_expression(text[start:])

    def has_safe_frontend_assignment(text: str) -> bool:
        if not frontend_expressions:
            return False
        return any(
            is_safe_frontend_assignment(text, match)
            for match in _SENSITIVE_ASSIGNMENT_PREFIX.finditer(text)
            if not _is_shell_parameter_assignment(match)
            and _is_sensitive_assignment_name(match.group("name"))
            and not is_source_structural_colon(text, match)
        )

    def replace_assignment(match: re.Match[str]) -> str:
        nonlocal redacted
        value = match.group("value")
        name = match.group("name")
        if _is_shell_parameter_assignment(match):
            return match.group(0)
        if not _is_sensitive_assignment_name(name):
            return match.group(0)
        if is_non_secret_assignment(match, value_group="value"):
            return match.group(0)
        if re.fullmatch(_SHELL_PARAMETER_REFERENCE, value):
            return match.group(0)
        if _is_generic_sensitive_name(name) and _is_safe_generic_value(value):
            return match.group(0)
        redacted = True
        quote = value[0] if value[:1] in {'"', "'"} and value[-1:] == value[:1] else ""
        return f"{match.group('prefix')}{quote}[REDACTED]{quote}"

    def replace_secret_assignment(match: re.Match[str]) -> str:
        if is_safe_frontend_assignment(match.string, match):
            return match.group(0)
        if is_source_structural_colon(match.string, match):
            return match.group(0)
        return replace_assignment(match)

    def replace_prefixed_token(match: re.Match[str]) -> str:
        nonlocal redacted
        redacted = True
        return match.group("prefix") + "[REDACTED]"

    def replace_url(match: re.Match[str]) -> str:
        nonlocal redacted
        redacted = True
        return match.group("prefix") + "[REDACTED]" + match.group("suffix")

    def mask_assignment_value(
        value: str,
        *,
        preserve_json: bool = False,
        sanitize_suffix: bool = True,
    ) -> str:
        """Return a safe, single-line representation of an assignment tail."""

        if path is not None and path.suffix.lower() == ".py":
            if preserve_json and (span := _python_value_span(value)) is not None:
                end, comment = span
                suffix = value[end:comment]
                if sanitize_suffix:
                    suffix = sanitize_known_secrets(
                        suffix,
                        literals=tuple(
                            match.group(1) for match in _SECRET_LITERAL.finditer(value[:end])
                        ),
                    )
                return '"[REDACTED]"' + suffix
            reference = _PYTHON_SUBSCRIPT_VALUE.match(value)
            if reference is not None and re.fullmatch(r"\s*[,}\]]*\s*", value[reference.end() :]):
                # 字符串键也可能是真实 token，不以包含敏感词为由放行。
                def mask_key(match: re.Match[str]) -> str:
                    literal = match.group("literal")
                    return match.group(0).replace(literal, literal[0] + "[REDACTED]" + literal[0])

                return (
                    _PYTHON_SUBSCRIPT_KEY.sub(mask_key, reference.group(0))
                    + value[reference.end() :]
                )

        def xml_suffix_boundary(text: str) -> int | None:
            boundary = text.find(">")
            if boundary <= 0:
                return None
            closing_tag = re.search(
                r"(?i)</(?:[A-Za-z_][A-Za-z0-9_.-]*:)?"
                r"[A-Za-z_][A-Za-z0-9_.-]*\s*>",
                text[boundary:],
            )
            return boundary if closing_tag is not None else None

        value_start = value[:1]
        if value_start in {'"', "'"}:
            escaped = False
            for index, character in enumerate(value[1:], start=1):
                if character == value_start and not escaped:
                    suffix = value[index + 1 :]
                    secret_literal = value[1:index]
                    if preserve_json and not re.search(r"(?:#|&&|\|\||[|;<>`]|\$\()", suffix):
                        sanitized_suffix = (
                            sanitize_known_secrets(suffix, literals=(secret_literal,))
                            if sanitize_suffix
                            else suffix
                        )
                        return value_start + "[REDACTED]" + value_start + sanitized_suffix
                    if re.fullmatch(r"\s*[,}\]]*\s*", suffix):
                        return value_start + "[REDACTED]" + value_start + suffix
                    if sanitize_suffix and suffix.lstrip().startswith(">"):
                        sanitized_suffix = sanitize_known_secrets(
                            suffix,
                            literals=(secret_literal,),
                        )
                        return value_start + "[REDACTED]" + value_start + sanitized_suffix
                    return value_start + "[REDACTED]" + value_start
                if character == "\\" and not escaped:
                    escaped = True
                else:
                    escaped = False
            return value_start + "[REDACTED]" + value_start

        boundary = xml_suffix_boundary(value) if sanitize_suffix else None
        if boundary is not None:
            secret_part = value[:boundary].rstrip()
            suffix = sanitize_known_secrets(value[boundary:], literals=(secret_part,))
            return "[REDACTED]" + suffix

        # Keep only closing delimiters that have no opener inside the value
        # (for example an outer call/dict/list), never delimiters that belong
        # to the secret value itself, a shell expansion, or a structured value.
        if not value.startswith(("$", "(", "[", "{")) and "${" not in value:
            return "[REDACTED]" + _unmatched_trailing_closers(value)
        return "[REDACTED]"

    def mask_repeated_assignment_literals(
        line: str,
        assignment: re.Match[str],
        value: str,
        *,
        preserve_json: bool = False,
        sanitized_prefix: str | None = None,
    ) -> str:
        prefix = line[: assignment.start()] if sanitized_prefix is None else sanitized_prefix
        prefix = mask_repeated_literals(
            prefix,
            tuple(literal_match.group(1) for literal_match in _SECRET_LITERAL.finditer(value)),
            shell_aware=True,
        )
        return (
            prefix
            + line[assignment.start() : assignment.end()]
            + mask_assignment_value(value, preserve_json=preserve_json)
        )

    def shell_word_end(text: str, start: int) -> int:
        """Find the end of one shell word, including nested expansions."""
        closing_for = {"(": ")", "[": "]", "{": "}"}
        delimiters: list[str] = []
        quote: str | None = None
        index = start
        while index < len(text):
            character = text[index]
            if quote is not None:
                if quote in {'"', "`"} and character == "\\":
                    index += 2
                    continue
                if character == quote:
                    quote = None
                index += 1
                continue
            if character == "\\":
                index += 2
                continue
            if character in {'"', "'", "`"}:
                quote = character
                index += 1
                continue
            if character in closing_for:
                delimiters.append(character)
                index += 1
                continue
            if delimiters and closing_for[delimiters[-1]] == character:
                delimiters.pop()
                index += 1
                continue
            if delimiters:
                index += 1
                continue
            if character.isspace() or character in ";|&#<>":
                break
            index += 1
        return index

    def shell_segment_has_command(text: str, end: int, command: str) -> bool:
        prefix = text[:end]
        boundaries = [prefix.rfind(separator) for separator in (";", "&&", "||", "|")]
        segment = prefix[max(boundaries, default=-1) + 1 :]
        return (
            re.search(
                rf"(?:^|[\s+\-])(?:[^\s]*/)?{re.escape(command)}(?:\s|$)",
                segment,
                re.IGNORECASE,
            )
            is not None
        )

    def mask_sensitive_options(
        line: str, *, python_inherited_command: bool = False
    ) -> tuple[str, bool, bool]:
        nonlocal redacted
        literals: list[str] = []
        short_changed = False
        other_changed = False
        cursor = 0
        while True:
            match = _SENSITIVE_OPTION_PREFIX.search(line, cursor)
            if match is None:
                break
            value_start = match.end()
            value_end = shell_word_end(line, value_start)
            if value_end <= value_start:
                cursor = value_start
                continue
            value = line[value_start:value_end]
            if re.fullmatch(_SHELL_PARAMETER_REFERENCE, value) is not None:
                cursor = value_end
                continue
            literals.extend(item.group(1) for item in _SECRET_LITERAL.finditer(value))
            set_option_continuation(value)
            redacted = True
            other_changed = True
            replacement = match.group("prefix") + mask_assignment_value(value)
            line = line[: match.start()] + replacement + line[value_end:]
            cursor = match.start() + len(replacement)

        short_candidates = sorted(
            [
                *(
                    (match.start(), "separate", match)
                    for match in _SHORT_PASSWORD_OPTION_PREFIX.finditer(line)
                ),
                *(
                    (match.start(), "attached", match)
                    for match in _ATTACHED_SHORT_PASSWORD_OPTION.finditer(line)
                ),
            ],
            key=lambda item: item[0],
        )
        python_spans = _python_single_line_string_spans(line) if python_source else ()
        python_sensitive_spans: dict[int, _PythonStringSpan] = {}
        if python_spans:
            filtered_candidates: list[tuple[int, str, re.Match[str]]] = []
            for candidate in short_candidates:
                start, _, _ = candidate
                span = _python_string_containing_start(python_spans, start)
                if span is None:
                    filtered_candidates.append(candidate)
                    continue
                if (
                    python_inherited_command
                    or _python_string_has_password_short_option(line, span, start)
                    or _python_argument_command_context(line, python_spans, span)
                ):
                    python_sensitive_spans[start] = span
                    filtered_candidates.append(candidate)
            short_candidates = filtered_candidates

        password_starts = _password_short_option_starts(
            line,
            tuple(dict.fromkeys(start for start, _, _ in short_candidates)),
        )
        replacements: list[tuple[int, int, str]] = []
        covered_until = -1

        def mask_python_next_argument(span: _PythonStringSpan) -> int | None:
            """Mask the next string argument and its concatenated literals."""

            nonlocal redacted, short_changed
            connected = _python_connected_string_spans(
                line,
                python_spans,
                span,
                first_gap=r"[\s,+]*",
                later_gap=r"[\s+]*",
            )[1:]
            replacement_end: int | None = None
            for next_span in connected:
                value = line[next_span.content_start : next_span.content_end]
                if not value or re.fullmatch(_SHELL_PARAMETER_REFERENCE, value) is not None:
                    continue
                literals.extend(item.group(1) for item in _SECRET_LITERAL.finditer(value))
                redacted = True
                short_changed = True
                replacements.append((next_span.content_start, next_span.content_end, "[REDACTED]"))
                replacement_end = next_span.end
            return replacement_end

        for start, kind, match in short_candidates:
            if start < covered_until or start not in password_starts:
                continue
            python_span = python_sensitive_spans.get(start)
            if python_span is not None:
                if kind == "separate":
                    value_start = match.end()
                    if value_start >= python_span.content_end:
                        if match.group("prefix").rstrip().endswith("="):
                            continue
                        next_end = mask_python_next_argument(python_span)
                        if next_end is not None:
                            covered_until = next_end
                        continue
                else:
                    value_start = match.start("value")
                    if value_start >= python_span.content_end:
                        next_end = mask_python_next_argument(python_span)
                        if next_end is not None:
                            covered_until = next_end
                        continue

                value_end = (
                    min(shell_word_end(line, value_start), python_span.content_end)
                    if kind == "separate"
                    else min(match.end(), python_span.content_end)
                )
                if value_end <= value_start:
                    continue
                value = line[value_start:value_end]
                if re.fullmatch(_SHELL_PARAMETER_REFERENCE, value) is not None:
                    continue
                literals.extend(item.group(1) for item in _SECRET_LITERAL.finditer(value))
                # A complete Python literal cannot continue a shell value onto
                # the next Python source line.  Keeping the value inside the
                # literal also preserves its closing quote.
                redacted = True
                short_changed = True
                replacements.append(
                    (
                        match.start(),
                        value_end,
                        match.group("prefix") + mask_assignment_value(value),
                    )
                )
                covered_until = value_end
                continue

            if kind == "separate":
                value_start = match.end()
                value_end = shell_word_end(line, value_start)
                if value_end <= value_start:
                    continue
                value = line[value_start:value_end]
                if re.fullmatch(_SHELL_PARAMETER_REFERENCE, value) is not None:
                    continue
                replacement_end = value_end
            else:
                value = match.group("value")
                replacement_end = match.end()
            literals.extend(item.group(1) for item in _SECRET_LITERAL.finditer(value))
            set_option_continuation(value)
            redacted = True
            short_changed = True
            replacements.append(
                (
                    match.start(),
                    replacement_end,
                    match.group("prefix") + mask_assignment_value(value),
                )
            )
            covered_until = replacement_end

        if replacements:
            parts: list[str] = []
            cursor = 0
            for start, end, replacement in replacements:
                parts.extend((line[cursor:start], replacement))
                cursor = end
            parts.append(line[cursor:])
            line = "".join(parts)

        cursor = 0
        while True:
            match = _REDIS_PASSWORD_OPTION_PREFIX.search(line, cursor)
            if match is None:
                break
            value_start = match.end()
            value_end = shell_word_end(line, value_start)
            if value_end <= value_start or not shell_segment_has_command(
                line, match.start(), "redis-cli"
            ):
                cursor = value_start
                continue
            value = line[value_start:value_end]
            if re.fullmatch(_SHELL_PARAMETER_REFERENCE, value) is not None:
                cursor = value_end
                continue
            literals.extend(item.group(1) for item in _SECRET_LITERAL.finditer(value))
            set_option_continuation(value)
            redacted = True
            other_changed = True
            replacement = match.group("prefix") + mask_assignment_value(value)
            line = line[: match.start()] + replacement + line[value_end:]
            cursor = match.start() + len(replacement)

        cursor = 0
        while True:
            match = _HTPASSWD_BATCH_PASSWORD_PREFIX.search(line, cursor)
            if match is None:
                break
            value_start = match.end()
            value_end = shell_word_end(line, value_start)
            if value_end <= value_start:
                cursor = value_start
                continue
            value = line[value_start:value_end]
            literals.extend(item.group(1) for item in _SECRET_LITERAL.finditer(value))
            set_option_continuation(value)
            redacted = True
            other_changed = True
            replacement = match.group("prefix") + mask_assignment_value(value)
            line = line[: match.start()] + replacement + line[value_end:]
            cursor = match.start() + len(replacement)

        cursor = 0
        while True:
            match = _USER_CREDENTIAL_OPTION_PREFIX.search(line, cursor)
            if match is None:
                break
            value_start = match.end()
            value_end = shell_word_end(line, value_start)
            if value_end <= value_start:
                cursor = value_start
                continue
            value = line[value_start:value_end]
            # ``-u`` is also used for non-secret flags.  Only the established
            # ``user:password`` credential form is fail-closed here.
            if ":" not in value:
                cursor = value_end
                continue
            literals.extend(item.group(1) for item in _SECRET_LITERAL.finditer(value))
            set_option_continuation(value)
            redacted = True
            other_changed = True
            replacement = match.group("prefix") + mask_assignment_value(value)
            line = line[: match.start()] + replacement + line[value_end:]
            cursor = match.start() + len(replacement)
        return (
            mask_repeated_literals(line, literals, shell_aware=True),
            short_changed,
            other_changed,
        )

    def mask_xml_attributes(attributes: str) -> str:
        return _XML_ATTRIBUTE.sub(
            lambda match: (
                match.group("prefix")
                + (
                    match.group("quote") + "[REDACTED]" + match.group("quote")
                    if match.group("quote") is not None
                    else "[REDACTED]"
                )
            ),
            attributes,
        )

    def mask_xml_opening_tag(tag: str) -> str:
        match = _XML_SECRET_TAG_OPEN.fullmatch(tag)
        if match is None:
            return tag
        attributes = match.group("attrs") or ""
        return match.group("prefix") + mask_xml_attributes(attributes) + match.group("close")

    def find_malformed_sensitive_xml_tag(
        text: str,
        cursor: int = 0,
    ) -> re.Match[str] | None:
        for candidate in _XML_TAG_NAME_PREFIX.finditer(text, cursor):
            if not _is_sensitive_assignment_name(candidate.group("name")):
                continue
            if _XML_SECRET_TAG_OPEN.match(text, candidate.start()) is None:
                return candidate
        return None

    def replace_line(line: str, *, python_inherited_command: bool = False) -> str:
        nonlocal redacted
        original_line = line
        # Regex tokenization cannot safely balance nested ``$()`` expressions.
        # If a sensitive assignment contains shell evaluation syntax, mask its
        # complete tail before narrower substitutions get a chance to expose
        # an inner command argument or a repeated value in a comment.
        source = source_body(line)
        source_offset = len(line) - len(source)

        def finish(result: str, *, strict_short_p: bool = False) -> str:
            """Establish the full command-head continuation after masking.

            An open quote, delimiter or trailing backslash on the whole source
            line is carried forward.  State set by ``set_option_continuation``
            is never cleared here; only an unambiguous literal mkdir/ssh/psql
            leading ``-p`` may end without a backslash continuation.
            """
            if result == original_line:
                return result
            quote, delimiters = shell_balance(source)
            # ``{}``/``[]`` belong to structured values handled by the
            # assignment paths; only parentheses actually continue a shell
            # command head (``(`` and ``$(``).
            if (
                quote is not None
                or "(" in delimiters
                or (not strict_short_p and source != _without_line_continuation_tail(source))
            ):
                set_shell_continuation(source, track_quotes=True)
            collect_heredoc_declarations(source)
            return result

        docker_space_assignment = next(
            (
                match
                for match in _DOCKER_SPACE_ASSIGNMENT_PREFIX.finditer(line)
                if not source[: max(0, match.start() - source_offset)].strip()
                and _is_sensitive_assignment_name(match.group("name"))
            ),
            None,
        )
        if docker_space_assignment is not None:
            value = line[docker_space_assignment.end() :]
            if (
                value.strip()
                and re.fullmatch(_SHELL_PARAMETER_REFERENCE, value) is None
                and not (
                    _is_generic_sensitive_name(docker_space_assignment.group("name"))
                    and _is_safe_generic_value(value)
                )
            ):
                set_assignment_continuation(
                    value,
                    docker_space_assignment.group(0),
                    len(source) - len(source.lstrip(" \t")),
                )
                redacted = True
                return finish(
                    mask_repeated_assignment_literals(
                        line,
                        docker_space_assignment,
                        value,
                        sanitized_prefix=sanitize_known_secrets(
                            line[: docker_space_assignment.start()]
                        ),
                    )
                )

        safe_frontend_assignment = False
        assignment = None
        for match in _SENSITIVE_ASSIGNMENT_PREFIX.finditer(line):
            if _is_shell_parameter_assignment(match) or not _is_sensitive_assignment_name(
                match.group("name")
            ):
                continue
            if is_source_structural_colon(line, match):
                continue
            if is_safe_frontend_assignment(line, match):
                safe_frontend_assignment = True
                break
            if is_non_secret_assignment(match):
                continue
            assignment = match
            break
        json_assignment = None
        for match in _JSON_KEY_PREFIX.finditer(line):
            if not _is_sensitive_json_key(match.group("key")):
                continue
            if is_safe_frontend_assignment(line, match):
                safe_frontend_assignment = True
                break
            if is_non_secret_assignment(match):
                continue
            json_assignment = match
            break
        if json_assignment is not None and (
            assignment is None or json_assignment.start() < assignment.start()
        ):
            value = line[json_assignment.end() :]
            # An escaped/otherwise non-identifier JSON key can bypass the
            # generic assignment matcher.  Keep the same multiline state
            # tracking here so an unterminated JSON string/object cannot leak
            # its continuation on the next diff line.
            set_assignment_continuation(
                value,
                json_assignment.group("prefix"),
                len(source_body(line)) - len(source_body(line).lstrip(" \t")),
            )
            redacted = True
            # The JSON branch returns early to preserve commas/brackets.  Sanitize
            # anything that precedes the key first; otherwise a URL credential,
            # auth header, or token before the JSON object would bypass the
            # later whole-line substitutions.
            prefix = sanitize_known_secrets(line[: json_assignment.start()])
            return finish(
                prefix
                + line[json_assignment.start() : json_assignment.end()]
                + mask_assignment_value(
                    value,
                    preserve_json=True,
                )
            )
        if assignment is not None:
            value = line[assignment.end() :]
            safe_generic_control_flow = (
                _is_generic_sensitive_name(assignment.group("name"))
                and _SAFE_GENERIC_CONTROL_FLOW.fullmatch(value) is not None
            )
            if (
                re.fullmatch(_SHELL_PARAMETER_REFERENCE, value) is None
                and not safe_generic_control_flow
            ):
                set_assignment_continuation(
                    value,
                    assignment.group(0),
                    len(source_body(line)) - len(source_body(line).lstrip(" \t")),
                )
                # Even a simple-looking assignment can repeat its value after
                # the first token (for example in an inline comment or a
                # following shell command).  Failing closed here prevents the
                # second occurrence from reaching the model.
                redacted = True
                prefix = sanitize_known_secrets(line[: assignment.start()])
                return finish(
                    mask_repeated_assignment_literals(
                        line,
                        assignment,
                        value,
                        preserve_json=_looks_like_json_assignment(line, assignment.start()),
                        sanitized_prefix=prefix,
                    )
                )
        xml_literals = [
            literal_match.group(1)
            for xml_match in _XML_SECRET_ELEMENT.finditer(line)
            if _is_sensitive_assignment_name(xml_match.group("name"))
            for literal_match in _SECRET_LITERAL.finditer(xml_match.group("secret"))
        ]
        line, _ = _XML_SECRET_ELEMENT.subn(replace_xml_secret, line)
        if xml_literals:
            line = mask_repeated_literals(line, xml_literals)
        # Consume the remainder of a sensitive opening tag.  A plain regex
        # substitution would leave inline secret text and would not establish
        # state for a tag that closes on a later diff line.
        # Always normalize sensitive opening tags so self-closing attributes
        # are masked as well; the helper skips elements already replaced by
        # ``_XML_SECRET_ELEMENT``.
        line = redact_xml_opening_line(line)
        line = _SHELL_PARAMETER_WITH_DEFAULT.sub(replace_parameter_default, line)
        if not safe_frontend_assignment:
            line = _SECRET_ASSIGNMENT.sub(replace_secret_assignment, line)
        line_before_options = line
        line, short_changed, other_changed = mask_sensitive_options(
            line, python_inherited_command=python_inherited_command
        )
        after_options = line
        line = apply_bounded_token_redactions(line)
        return finish(
            line,
            strict_short_p=(
                short_changed
                and not other_changed
                and line_before_options == original_line
                and line == after_options
                and _literal_safe_short_p_line(source)
            ),
        )

    def replace_space_separated_secret(match: re.Match[str]) -> str:
        nonlocal redacted
        value = match.group("value")
        unquoted = value
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            unquoted = value[1:-1]
        # The pattern is anchored to the start of a changed/config line or a
        # command separator, so an alphabetic value is still credential data.
        # Preserve only explicit non-secret control values and symbolic shell
        # references; ordinary prose elsewhere on the line never matches.
        if (
            _is_safe_generic_value(unquoted)
            or re.fullmatch(_SHELL_PARAMETER_REFERENCE, unquoted) is not None
        ):
            return match.group(0)
        redacted = True
        return f"{match.group('prefix')}[REDACTED]"

    def replace_xml_secret(match: re.Match[str]) -> str:
        nonlocal redacted
        if not _is_sensitive_assignment_name(match.group("name")):
            return match.group(0)
        redacted = True
        return mask_xml_opening_tag(match.group("open")) + "[REDACTED]" + match.group("close")

    def redact_xml_opening_line(line: str) -> str:
        """Redact inline XML secret content and establish multiline state."""
        nonlocal redacted, xml_secret_tag, xml_secret_literals, xml_stream
        match = None
        for candidate in _XML_SECRET_TAG_OPEN.finditer(line):
            if not _is_sensitive_assignment_name(candidate.group("name")):
                continue
            candidate_remainder = line[candidate.end() :]
            candidate_closing = re.search(
                rf"(?i)</{re.escape(candidate.group('name'))}\s*>", candidate_remainder
            )
            # A complete element was already replaced by
            # ``_XML_SECRET_ELEMENT``.  Skip that safe marker so a later
            # unclosed sensitive element on the same line can still be found.
            if (
                candidate_remainder.startswith("[REDACTED]")
                and candidate_closing is not None
                and candidate_remainder[: candidate_closing.start()].strip() == "[REDACTED]"
            ):
                continue
            match = candidate
            break
        if match is None:
            malformed = find_malformed_sensitive_xml_tag(line)
            if malformed is None:
                return line
            redacted = True
            name = malformed.group("name")
            prefix = sanitize_known_secrets(line[: malformed.start()])
            remainder = line[malformed.end() :]
            closing = re.search(rf"(?i)</{re.escape(name)}\s*>", remainder)
            self_closing = remainder.find("/>")
            if self_closing != -1 and (closing is None or self_closing < closing.start()):
                literals = tuple(
                    literal.group(1)
                    for literal in _SECRET_LITERAL.finditer(remainder[:self_closing])
                )
                suffix = sanitize_known_secrets(
                    remainder[self_closing + 2 :],
                    literals=literals,
                )
                return prefix + f"<{name} [REDACTED]/>" + suffix
            if closing is not None:
                literals = tuple(
                    literal.group(1)
                    for literal in _SECRET_LITERAL.finditer(remainder[: closing.start()])
                )
                suffix = sanitize_known_secrets(
                    remainder[closing.end() :],
                    literals=literals,
                )
                return (
                    prefix
                    + f"<{name}>[REDACTED]"
                    + remainder[closing.start() : closing.end()]
                    + suffix
                )
            xml_secret_tag = name
            xml_stream = line_stream
            xml_secret_literals = tuple(
                literal.group(1) for literal in _SECRET_LITERAL.finditer(remainder)
            )
            return prefix + f"<{name}>[REDACTED]"

        redacted = True
        opening = match.group("prefix") + mask_xml_attributes(match.group("attrs") or "")
        opening += match.group("close")
        remainder = line[match.end() :]
        if match.group("close") == "/>" or opening.endswith("/>"):
            return line[: match.start()] + opening + sanitize_known_secrets(remainder)

        closing = re.search(rf"(?i)</{re.escape(match.group('name'))}\s*>", remainder)
        if closing is not None:
            literals = tuple(
                dict.fromkeys(
                    literal_match.group(1)
                    for literal_match in _SECRET_LITERAL.finditer(remainder[: closing.start()])
                )
            )
            suffix = sanitize_known_secrets(remainder[closing.end() :], literals=literals)
            return (
                line[: match.start()]
                + opening
                + "[REDACTED]"
                + remainder[closing.start() : closing.end()]
                + suffix
            )

        xml_secret_tag = match.group("name")
        xml_stream = line_stream
        xml_secret_literals = tuple(
            dict.fromkeys(
                literal_match.group(1) for literal_match in _SECRET_LITERAL.finditer(remainder)
            )
        )
        return line[: match.start()] + opening + "[REDACTED]"

    def sanitize_xml_fragments(text: str) -> str:
        """Redact XML secret elements in text that follows a special block."""
        nonlocal redacted
        sanitized, _ = _XML_SECRET_ELEMENT.subn(replace_xml_secret, text)
        cursor = 0
        chunks: list[str] = []
        while True:
            match = next(
                (
                    candidate
                    for candidate in _XML_SECRET_TAG_OPEN.finditer(sanitized, cursor)
                    if _is_sensitive_assignment_name(candidate.group("name"))
                ),
                None,
            )
            if match is None:
                chunks.append(sanitized[cursor:])
                break
            chunks.append(sanitized[cursor : match.start()])
            opening = match.group("prefix") + mask_xml_attributes(match.group("attrs") or "")
            opening += match.group("close")
            if match.group("close") == "/>" or opening.endswith("/>"):
                chunks.append(opening)
                cursor = match.end()
                continue
            closing = re.search(
                rf"(?i)</{re.escape(match.group('name'))}\s*>",
                sanitized[match.end() :],
            )
            if closing is None:
                chunks.append(opening + "[REDACTED]")
                break
            closing_start = match.end() + closing.start()
            closing_end = match.end() + closing.end()
            chunks.append(opening + "[REDACTED]" + sanitized[closing_start:closing_end])
            cursor = closing_end
        sanitized = "".join(chunks)

        # Malformed XML must not become an escape hatch.  A raw ``<`` inside a
        # quoted attribute is invalid XML, but an attacker-controlled MR can
        # still contain it; discard the malformed attributes/content rather
        # than assuming that parsers downstream will reject the file first.
        chunks = []
        cursor = 0
        while True:
            malformed = find_malformed_sensitive_xml_tag(sanitized, cursor)
            if malformed is None:
                chunks.append(sanitized[cursor:])
                break
            redacted = True
            chunks.append(sanitized[cursor : malformed.start()])
            name = malformed.group("name")
            remainder = sanitized[malformed.end() :]
            closing = re.search(rf"(?i)</{re.escape(name)}\s*>", remainder)
            self_closing = remainder.find("/>")
            if self_closing != -1 and (closing is None or self_closing < closing.start()):
                chunks.append(f"<{name} [REDACTED]/>")
                cursor = malformed.end() + self_closing + 2
                continue
            if closing is None:
                chunks.append(f"<{name}>[REDACTED]")
                break
            chunks.append(f"<{name}>[REDACTED]" + remainder[closing.start() : closing.end()])
            cursor = malformed.end() + closing.end()
        return "".join(chunks)

    def _looks_like_json_assignment(line: str, assignment_start: int) -> bool:
        source = source_body(line)
        prefix_offset = len(line) - len(source)
        prefix = source[: max(0, assignment_start - prefix_offset)]
        if prefix.rstrip().endswith(("{", "[", ",")):
            return True
        # Python 跨行字典的后续键前只有缩进，仍须保留并脱敏后续项和闭合符。
        return (
            path is not None
            and path.suffix.lower() == ".py"
            and not prefix.strip()
            and re.match(r"[\"'][A-Za-z_]\w*[\"']\s*:", line[assignment_start:]) is not None
        )

    def sanitize_inline_specials(text: str) -> str:
        """Redact single-line PEM/triple-quoted blocks without opening state."""
        nonlocal redacted
        chunks: list[str] = []
        cursor = 0
        while cursor < len(text):
            pem = _PEM_BEGIN.search(text, cursor)
            triple = next(
                (
                    candidate
                    for candidate in _TRIPLE_ASSIGNMENT_START.finditer(text, cursor)
                    if _is_sensitive_assignment_name(candidate.group("name"))
                ),
                None,
            )
            candidates = [candidate for candidate in (pem, triple) if candidate is not None]
            if not candidates:
                chunks.append(text[cursor:])
                break
            special = min(candidates, key=lambda candidate: candidate.start())
            chunks.append(text[cursor : special.start()])
            redacted = True
            if special is pem:
                closing = _PEM_END.search(text, special.end())
                chunks.append("[REDACTED PEM BLOCK]")
                if closing is None:
                    break
                cursor = closing.end()
                continue
            quote = special.group("quote")
            closing_index = text.find(quote, special.end())
            chunks.append(text[special.start() : special.end()] + "[REDACTED]")
            if closing_index == -1:
                break
            chunks.append(quote)
            cursor = closing_index + len(quote)
        return "".join(chunks)

    def replace_common_token(match: re.Match[str]) -> str:
        nonlocal redacted
        redacted = True
        return "[REDACTED]"

    def apply_bounded_token_redactions(text: str) -> str:
        text = _BEARER_TOKEN.sub(replace_prefixed_token, text)
        text = _BASIC_TOKEN.sub(replace_prefixed_token, text)
        text = _AUTH_SCHEME_TOKEN.sub(replace_prefixed_token, text)
        text = _URL_CREDENTIAL.sub(replace_url, text)
        text = _SPACE_SEPARATED_SECRET.sub(replace_space_separated_secret, text)
        for token_pattern in _COMMON_SECRET_TOKENS:
            text = token_pattern.sub(replace_common_token, text)
        return text

    def replace_parameter_default(match: re.Match[str]) -> str:
        nonlocal redacted
        if not _is_sensitive_assignment_name(match.group("name")):
            return match.group(0)
        redacted = True
        return match.group("prefix") + "[REDACTED]}"

    def mask_sensitive_assignment_tail(text: str) -> str:
        """Mask the complete tail of the first unsafe sensitive assignment.

        This is deliberately performed before the narrow regex substitutions in
        ``sanitize_known_secrets``.  It prevents an unmatched quote or shell
        operator from surviving a callback that only recognized the first word,
        while ``sanitize_suffix=False`` keeps structured JSON processing
        iterative instead of recursing once per key.
        """
        chunks: list[str] = []
        cursor = 0
        limit = len(text)
        for match in _SENSITIVE_ASSIGNMENT_PREFIX.finditer(text):
            if match.start() < cursor or match.start() >= limit:
                continue
            if _is_shell_parameter_assignment(match) or not _is_sensitive_assignment_name(
                match.group("name")
            ):
                continue
            if is_source_structural_colon(text, match) or is_non_secret_assignment(match):
                continue
            if is_safe_frontend_assignment(text, match):
                chunks.append(text[cursor:])
                return "".join(chunks)
            value = text[match.end() :]
            if (
                path is not None
                and path.suffix.lower() == ".py"
                and _looks_like_json_assignment(text, match.start())
                and (span := _python_value_span(value)) is not None
            ):
                end, comment = span
                chunks.extend((text[cursor : match.end()], '"[REDACTED]"'))
                cursor = match.end() + end
                limit = min(limit, match.end() + comment)
                continue
            if re.fullmatch(_SHELL_PARAMETER_REFERENCE, value) is not None:
                continue
            if (
                _is_generic_sensitive_name(match.group("name"))
                and _SAFE_GENERIC_CONTROL_FLOW.fullmatch(value) is not None
            ):
                continue
            return (
                "".join(chunks)
                + text[cursor : match.start()]
                + match.group(0)
                + mask_assignment_value(
                    value,
                    preserve_json=_looks_like_json_assignment(text, match.start()),
                    sanitize_suffix=False,
                )
            )
        return "".join(chunks) + text[cursor:limit]

    def sanitize_known_secrets(
        text: str,
        *,
        literals: tuple[str, ...] = (),
    ) -> str:
        """Apply every bounded, format-aware redactor to preserved syntax."""
        sanitized = sanitize_inline_specials(text)
        sanitized = mask_sensitive_assignment_tail(sanitized)
        sanitized = sanitize_xml_fragments(sanitized)
        sanitized = mask_repeated_literals(sanitized, literals)
        sanitized = _SHELL_PARAMETER_WITH_DEFAULT.sub(replace_parameter_default, sanitized)
        if not has_safe_frontend_assignment(sanitized):
            sanitized = _SECRET_ASSIGNMENT.sub(replace_secret_assignment, sanitized)
        sanitized, _, _ = mask_sensitive_options(sanitized)
        sanitized = apply_bounded_token_redactions(sanitized)
        return sanitized

    def sanitize_localization_entry(line: str) -> str | None:
        if not localization_catalog:
            return None
        match = _LOCALIZATION_JSON_STRING_ENTRY.fullmatch(line)
        if match is None or not _is_sensitive_json_key(match.group("key")):
            return None
        # Locale catalogs ship as user-visible text, so a credential-like key
        # names the message instead of classifying its value.  Only relax a
        # complete JSON string entry; its contents still pass through every
        # format-aware and high-confidence token redactor below.
        try:
            value = json.loads(match.group("value"))
        except (TypeError, json.JSONDecodeError):
            return None
        if not isinstance(value, str):
            return None
        return (
            match.group("prefix")
            + sanitize_known_secrets(match.group("value"))
            + match.group("suffix")
        )

    def line_prefix(body: str) -> str:
        return body[:1] if body[:1] in {"+", "-", " "} else ""

    def reset_state_on_stream_switch(stream: str | None) -> None:
        """Do not carry a secret block from removed code into added code."""

        nonlocal triple_quote, pem_active, continuation_kind, continuation_quote
        nonlocal continuation_delimiters, continuation_indent, continuation_stream
        nonlocal xml_secret_tag, xml_secret_literals, xml_stream
        nonlocal triple_literals, triple_stream, pem_literals, pem_stream
        nonlocal heredoc_pending, heredoc_delimiters, heredoc_fail_closed
        nonlocal heredoc_delay, heredoc_stream
        if stream is None:
            return
        if continuation_kind is not None and continuation_stream not in (None, stream):
            continuation_kind = None
            continuation_quote = None
            continuation_delimiters = ()
            continuation_indent = 0
            continuation_stream = None
        if (
            heredoc_pending or heredoc_delimiters or heredoc_fail_closed
        ) and heredoc_stream not in (None, stream):
            heredoc_pending = ()
            heredoc_delimiters = ()
            heredoc_fail_closed = False
            heredoc_delay = False
            heredoc_stream = None
        if triple_quote is not None and triple_stream not in (None, stream):
            triple_quote = None
            triple_literals = ()
            triple_stream = None
        if pem_active and pem_stream not in (None, stream):
            pem_active = False
            pem_literals = ()
            pem_stream = None
        if xml_secret_tag is not None and xml_stream not in (None, stream):
            xml_secret_tag = None
            xml_secret_literals = ()
            xml_stream = None

    def redact_hunk_header(body: str) -> str:
        nonlocal triple_quote, pem_active, continuation_kind, continuation_quote
        nonlocal continuation_delimiters, continuation_indent, xml_secret_tag
        nonlocal continuation_stream, xml_stream, triple_literals, triple_stream
        nonlocal pem_literals, pem_stream, xml_secret_literals
        nonlocal heredoc_pending, heredoc_delimiters, heredoc_fail_closed
        nonlocal heredoc_delay, heredoc_stream
        match = _HUNK_HEADER_FULL.fullmatch(body)
        if match is None or not match.group("context"):
            return body
        saved_state = (
            triple_quote,
            pem_active,
            continuation_kind,
            continuation_quote,
            continuation_delimiters,
            continuation_indent,
            continuation_stream,
            xml_secret_tag,
            xml_stream,
            triple_literals,
            triple_stream,
            pem_literals,
            pem_stream,
            xml_secret_literals,
            heredoc_pending,
            heredoc_delimiters,
            heredoc_fail_closed,
            heredoc_delay,
            heredoc_stream,
        )
        sanitized = replace_line(sanitize_inline_specials(match.group("context")))
        (
            triple_quote,
            pem_active,
            continuation_kind,
            continuation_quote,
            continuation_delimiters,
            continuation_indent,
            continuation_stream,
            xml_secret_tag,
            xml_stream,
            triple_literals,
            triple_stream,
            pem_literals,
            pem_stream,
            xml_secret_literals,
            heredoc_pending,
            heredoc_delimiters,
            heredoc_fail_closed,
            heredoc_delay,
            heredoc_stream,
        ) = saved_state
        # The helper above intentionally updates redacted but must not
        # carry a continuation opened by hunk metadata into actual diff lines.
        return match.group("prefix") + sanitized

    output: list[str] = []
    for line_index, raw_line in enumerate(diff.splitlines(keepends=True)):
        body, ending = _line_ending(raw_line)
        line_stream = body[:1] if body[:1] in {"+", "-"} else None
        reset_state_on_stream_switch(line_stream)

        if body.startswith("diff --git "):
            in_hunk = False
            oversized_streams.clear()
            xml_secret_tag = None
            xml_secret_literals = ()
            xml_stream = None
            triple_quote = None
            triple_literals = ()
            triple_stream = None
            pem_active = False
            pem_literals = ()
            pem_stream = None
            heredoc_pending = ()
            heredoc_delimiters = ()
            heredoc_fail_closed = False
            heredoc_delay = False
            heredoc_stream = None
            python_frames.clear()
        elif _HUNK_HEADER.match(body):
            in_hunk = True
            if line_index not in placeholder_lines:
                python_frames.clear()

        if heredoc_pending and (not heredoc_delay or continuation_kind is None):
            # No construct after the declarations is still open (or every one
            # has closed), so the command head ended and heredoc bodies start.
            heredoc_delimiters = heredoc_pending
            heredoc_pending = ()
            heredoc_delay = False

        if heredoc_fail_closed or heredoc_delimiters:
            if _HUNK_HEADER.match(body):
                # A hunk header is a positional marker, never a heredoc
                # terminator.  Keep it structural while the bodies stay masked.
                redacted = True
                output.append(redact_hunk_header(body) + ending)
                continue
            redacted = True
            output.append(mask_body(body) + ending)
            if heredoc_delimiters:
                delimiter, strip_tabs = heredoc_delimiters[0]
                source = source_body(body)
                candidate = source.lstrip("\t") if strip_tabs else source
                if candidate == delimiter:
                    heredoc_delimiters = heredoc_delimiters[1:]
                    if not heredoc_delimiters:
                        heredoc_stream = None
            continue

        if max_line_chars is not None and len(body) > max_line_chars:
            # A line larger than a model chunk is guaranteed to be omitted by
            # the planner.  Replace it before running format-aware regexes,
            # retain a content-bound digest for deterministic plan hashes, and
            # fail closed for the affected diff stream until the next file.
            redacted = True
            if line_stream is None:
                oversized_streams.update({"+", "-"})
            else:
                oversized_streams.add(line_stream)
            hunk_header = _HUNK_HEADER_FULL.match(body)
            prefix = hunk_header.group("prefix") if hunk_header is not None else line_prefix(body)
            digest = hashlib.sha256(body.encode()).hexdigest()[:24]
            body = f"{prefix}[REDACTED LONG LINE sha256={digest}]"
            if len(body) <= max_line_chars:
                body += " " * (max_line_chars + 1 - len(body))
            output.append(body + ending)
            continue

        if oversized_streams and _HUNK_HEADER.match(body):
            output.append(redact_hunk_header(body) + ending)
            continue

        if oversized_streams and (line_stream is None or line_stream in oversized_streams):
            # The omitted line could have opened a multiline secret at any
            # offset.  Do not attempt to infer a safe closing point from later
            # attacker-controlled text; only the next file is a trust boundary.
            redacted = True
            output.append(mask_body(body) + ending)
            continue

        if continuation_kind is not None:
            source = source_body(body)
            if body.startswith("diff --git "):
                continuation_kind = None
                continuation_quote = None
                continuation_delimiters = ()
                continuation_stream = None
            elif _HUNK_HEADER.match(body):
                # A secret can span omitted context between two hunks.  Keep
                # the continuation state while sanitizing optional context.
                output.append(redact_hunk_header(body) + ending)
                continue
            elif continuation_kind == "indent":
                indent = len(source) - len(source.lstrip(" \t"))
                if not source.strip() or indent > continuation_indent:
                    redacted = True
                    output.append(mask_body(body) + ending)
                    continue
                continuation_kind = None
                continuation_stream = None
            else:
                redacted = True
                output.append(mask_body(body) + ending)
                advance_shell_continuation(source)
                collect_heredoc_declarations(source)
                continue

        if triple_quote is not None:
            if _HUNK_HEADER.match(body):
                output.append(redact_hunk_header(body) + ending)
                continue
            closing = body.find(triple_quote)
            redacted = True
            if closing == -1:
                triple_literals = tuple(
                    dict.fromkeys(
                        (*triple_literals, *(m.group(1) for m in _SECRET_LITERAL.finditer(body)))
                    )
                )
                body = line_prefix(body) + "[REDACTED]"
            else:
                triple_literals = tuple(
                    dict.fromkeys(
                        (
                            *triple_literals,
                            *(m.group(1) for m in _SECRET_LITERAL.finditer(body[:closing])),
                        )
                    )
                )
                suffix = sanitize_known_secrets(
                    body[closing + len(triple_quote) :], literals=triple_literals
                )
                body = line_prefix(body) + triple_quote + suffix
                triple_quote = None
                triple_literals = ()
                triple_stream = None
            output.append(body + ending)
            continue

        if pem_active:
            if _HUNK_HEADER.match(body):
                output.append(redact_hunk_header(body) + ending)
                continue
            redacted = True
            pem_closing = _PEM_END.search(body)
            if pem_closing is None:
                pem_literals = tuple(
                    dict.fromkeys(
                        (*pem_literals, *(m.group(1) for m in _SECRET_LITERAL.finditer(body)))
                    )
                )
                body = line_prefix(body) + "[REDACTED PEM BLOCK]"
            else:
                pem_literals = tuple(
                    dict.fromkeys(
                        (
                            *pem_literals,
                            *(
                                m.group(1)
                                for m in _SECRET_LITERAL.finditer(body[: pem_closing.start()])
                            ),
                        )
                    )
                )
                suffix = sanitize_known_secrets(body[pem_closing.end() :], literals=pem_literals)
                body = line_prefix(body) + "[REDACTED PEM BLOCK]" + suffix
                pem_active = False
                pem_literals = ()
                pem_stream = None
            output.append(body + ending)
            continue

        if xml_secret_tag is not None:
            if _HUNK_HEADER.match(body):
                output.append(redact_hunk_header(body) + ending)
                continue
            xml_closing = re.search(
                rf"(?i)</{re.escape(xml_secret_tag)}\s*>",
                body,
            )
            redacted = True
            if xml_closing is None:
                xml_secret_literals = tuple(
                    dict.fromkeys(
                        (
                            *xml_secret_literals,
                            *(m.group(1) for m in _SECRET_LITERAL.finditer(body)),
                        )
                    )
                )
                body = mask_body(body)
            else:
                xml_secret_literals = tuple(
                    dict.fromkeys(
                        (
                            *xml_secret_literals,
                            *(
                                m.group(1)
                                for m in _SECRET_LITERAL.finditer(body[: xml_closing.start()])
                            ),
                        )
                    )
                )
                suffix = sanitize_known_secrets(
                    body[xml_closing.start() :], literals=xml_secret_literals
                )
                body = line_prefix(body) + "[REDACTED]" + suffix
                xml_secret_tag = None
                xml_secret_literals = ()
                xml_stream = None
            output.append(body + ending)
            continue

        if _HUNK_HEADER_FULL.match(body):
            output.append(redact_hunk_header(body) + ending)
            continue

        if not in_hunk and body.startswith(("--- ", "+++ ")):
            # File headers are metadata, but paths can still contain an
            # assignment-like or URL-embedded secret.  Sanitize the header
            # without treating it as hunk content, so line mapping is intact.
            output.append(replace_line(sanitize_inline_specials(body)) + ending)
            continue

        pem_begin = _PEM_BEGIN.search(body)
        if pem_begin is not None:
            redacted = True
            prefix = sanitize_known_secrets(body[: pem_begin.start()])
            pem_end = _PEM_END.search(body, pem_begin.end())
            if pem_end is None:
                pem_literals = tuple(
                    dict.fromkeys(
                        m.group(1) for m in _SECRET_LITERAL.finditer(body[pem_begin.end() :])
                    )
                )
                body = prefix + "[REDACTED PEM BLOCK]"
                pem_active = True
                pem_stream = line_stream
            else:
                literals = [
                    literal_match.group(1)
                    for literal_match in _SECRET_LITERAL.finditer(
                        body[pem_begin.end() : pem_end.start()]
                    )
                ]
                suffix = sanitize_known_secrets(body[pem_end.end() :], literals=tuple(literals))
                body = prefix + "[REDACTED PEM BLOCK]" + suffix
            output.append(body + ending)
            continue

        triple = _TRIPLE_ASSIGNMENT_START.search(body)
        if triple is not None and _is_sensitive_assignment_name(triple.group("name")):
            redacted = True
            prefix = sanitize_known_secrets(body[: triple.start()])
            quote = triple.group("quote")
            closing = body.find(quote, triple.end())
            if closing == -1:
                body = prefix + body[triple.start() : triple.end()] + "[REDACTED]"
                triple_quote = quote
                triple_stream = line_stream
            else:
                literals = [
                    literal_match.group(1)
                    for literal_match in _SECRET_LITERAL.finditer(body[triple.end() : closing])
                ]
                suffix = sanitize_known_secrets(
                    body[closing + len(quote) :], literals=tuple(literals)
                )
                body = prefix + body[triple.start() : triple.end()] + "[REDACTED]" + quote + suffix
            output.append(body + ending)
            continue

        python_inherited_command = python_source and any(
            frame.password_command for frame in python_frames
        )
        if python_source:
            body = process_python_line(body)
        localization_entry = sanitize_localization_entry(body)
        output.append(
            (
                localization_entry
                if localization_entry is not None
                else replace_line(
                    body,
                    python_inherited_command=python_inherited_command,
                )
            )
            + ending
        )

    return "".join(output), redacted
