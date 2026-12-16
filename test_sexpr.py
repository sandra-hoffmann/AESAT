"""Tests for the S-expression functions in gp_tree.py.

Run in the directory that contains gp_tree.py: python3 -m unittest test_sexpr
"""
import unittest

from gp_tree import FormulaError, parse, parse_sexpr, show, show_in_text, to_prefix, to_sexpr

# accepted formulas from run_20261203_190641_aesat-10-d1
LOGGED = [
    "+ * + 1 * 0.3 ceig * extdegrat * * -1 path 4 -0.45 0 0 * 3 scc * + 1 * 0.1 ceig path 0 0 3 0.4",
    "+ * + 1 * 0.3 ceig * extdegrat * * -1 path 4 -0.45 0 0 * 3 scc * 5 * + 1 * -0.2 ceig path 0 0 3 0.4",
    "+ * scc 1000 + * extdegrat * -1 * outpath inpath * scc 100",
    "+ * scc 10 * * * * * * + 1 * 0.3 ceig extdegrat -1 path 4 -0.45 0 0 path 0 0 4 0.35 scc 3",
    "+ * scc 7 * extdegrat * -1 * path 4 -0.5 0 0 * path 0 0 3 0.4 * scc 10",
    "+ * + 1 * 0.5 ceig * extdegrat * * -1 path 4 -0.45 0 0 * 3 scc + * 5 path 0 0 4 0.35 * -1 ceig",
    "+ * * + 1 * 0.5 ceig + extdegrat * 0.3 scc * -1 path 4 -0.45 0 0 * * 5 path 0 0 4 0.35 * -1 ceig",
    "+ * * + 1 * 0.2 ceig + extdegrat * 0.05 scc * -1 path 4 -0.45 0 0 * * 5 path 0 0 3 0.4 * -1 ceig",
    "+ * + 1 * 0.4 ceig * extdegrat * * -1 path 4 -0.45 0 0 * 3 scc * 5 * + 1 * 0.05 path 4 -0.3 0 0 * + 1 * -0.2 ceig path 0 0 3 0.4",
    "+ * + 1 * 0.3 ceig * extdegrat * * -1 path 4 -0.45 0 0 * 3 scc * 5 * + 1 * 0.05 * -1 indeg path 0 0 3 0.4",
    "+ * * + 1 * 0.2 ceig + extdegrat * 0.05 scc * -1 path 4 -0.45 0 0 * * * 5 + 1 * 0.05 path 4 -0.3 0 0 path 0 0 3 0.4 * -1 ceig",
]

ERRORS = [
    ("", "empty"),
    ("(* 5)", "'(* 5)': '*' needs at least 2 operands, got 1"),
    ("(+ 1)", "'(+ 1)': '+' needs at least 2 operands, got 1"),
    ("(- 1 2 3)", "'(- 1 2 3)': '-' needs exactly 2 operands, got 3"),
    ("(/ 1)", "'/' needs exactly 2 operands, got 1"),
    ("(+ (* 5 (path 0 0 3 0.4)) (* -1 ceig)", "never closed"),
    ("(+ 1 2))", "unexpected ')'"),
    ("(+ 1 2) (* 3 4)", "text left over"),
    ("(path 0 0 3)", "'path' needs 4 parameters, got 3"),
    ("(path 0 0 3 scc)", "the parameters of 'path' must be numbers, got 'scc'"),
    ("(path 0 0 (+ 1 2) 0.4)", "must be numbers, got '(+ 1 2)'"),
    ("(+ (ceig) 1)", "'(ceig)': 'ceig' has no parameters"),
    ("(+ cieg 1)", "unknown symbol 'cieg'"),
    ("(foo 1 2)", "unknown symbol 'foo'"),
    ("(* 5 path 0 0 3 0.4)", "'path' takes 4 parameters and needs parentheses"),
    ("(+ * 1)", "operator '*' outside parentheses"),
    ("((+ 1 2) 3)", "must start with an operator"),
    ("(1 2)", "not with a number"),
    ("(+ () 1)", "empty parentheses"),
    ("(+ nan 1)", "unknown symbol 'nan'"),
]


class RoundTrip(unittest.TestCase):
    def test_prefix(self):
        for formula in LOGGED:
            with self.subTest(formula=formula):
                self.assertEqual(to_prefix(parse(formula)), formula)

    def test_sexpr(self):
        for formula in LOGGED:
            with self.subTest(formula=formula):
                sexpr = to_sexpr(parse(formula))
                self.assertEqual(to_prefix(parse_sexpr(sexpr)), formula)
                self.assertEqual(to_sexpr(parse_sexpr(sexpr)), sexpr)


class Shape(unittest.TestCase):
    def test_additive_and_multiplicative_reach(self):
        # the reach summand of #42 is additive, the one of #51 multiplicative; the
        # S-expression shows the difference that the prefix string hides
        self.assertEqual(to_sexpr(parse("+ * 5 path 0 0 4 0.35 * -1 ceig")),
                         "(+ (* 5 (path 0 0 4 0.35)) (* -1 ceig))")
        self.assertEqual(to_sexpr(parse("* * 5 path 0 0 4 0.35 * -1 ceig")),
                         "(* (* 5 (path 0 0 4 0.35)) -1 ceig)")

    def test_whitespace_and_power(self):
        self.assertEqual(to_prefix(parse_sexpr("  (^\n  (+ indeg 1)\t-1 ) ")),
                         "^ + indeg 1 -1")

    def test_bare_term_and_constant(self):
        self.assertEqual(to_prefix(parse_sexpr("ceig")), "ceig")
        self.assertEqual(to_prefix(parse_sexpr("-0.5")), "-0.5")

    def test_terms_argument(self):
        # a term outside TERMS is accepted once it is passed in
        self.assertEqual(to_prefix(parse_sexpr("(+ self_attack 1)", terms={"self_attack"})),
                         "+ self_attack 1")
        with self.assertRaises(FormulaError):
            parse_sexpr("(+ self_attack 1)")


class Variadic(unittest.TestCase):
    def test_sum_is_right_nested(self):
        self.assertEqual(to_prefix(parse_sexpr("(+ (* 1000 scc) (* -10 ceig) (* 50 outdeg))")),
                         "+ * 1000 scc + * -10 ceig * 50 outdeg")

    def test_product(self):
        self.assertEqual(to_prefix(parse_sexpr("(* 50 extdegrat -1 outpath inpath)")),
                         "* 50 * extdegrat * -1 * outpath inpath")

    def test_nested_and_flat_give_the_same_tree(self):
        self.assertEqual(to_prefix(parse_sexpr("(+ a (+ b c))", terms={"a", "b", "c"})),
                         to_prefix(parse_sexpr("(+ a b c)", terms={"a", "b", "c"})))

    def test_left_nesting_is_kept(self):
        self.assertEqual(to_sexpr(parse("+ + scc indeg outdeg")), "(+ (+ scc indeg) outdeg)")
        self.assertEqual(to_prefix(parse_sexpr("(+ (+ scc indeg) outdeg)")), "+ + scc indeg outdeg")

    def test_only_plus_and_times(self):
        self.assertEqual(to_sexpr(parse("- scc - indeg outdeg")), "(- scc (- indeg outdeg))")


class Prompts(unittest.TestCase):
    def test_show(self):
        self.assertEqual(show("+ * 5 path 0 0 3 0.4 * -1 ceig"),
                         "(+ (* 5 (path 0 0 3 0.4)) (* -1 ceig))")
        self.assertEqual(show("(* 5"), "(* 5")      # rejected LLM text stays as it is
        self.assertEqual(show(None), "")

    def test_show_in_text(self):
        cases = [
            ("The best is `+ * scc 1000 * -1 * outpath inpath`, score 1.0.",
             "The best is `(+ (* scc 1000) (* -1 outpath inpath))`, score 1.0."),
            ("- + * 2 scc indeg -> 3.5", "- (+ (* 2 scc) indeg) -> 3.5"),
            ("  - + * scc 1000 * -1 * outpath inpath 1.0",
             "  - (+ (* scc 1000) (* -1 outpath inpath)) 1.0"),
            ("Use * 5 path 0 0 3 0.4 as reach.", "Use (* 5 (path 0 0 3 0.4)) as reach."),
            ("deg form: * -0.01 deg 1 1; done", "deg form: (* -0.01 (deg 1 1)); done"),
            ("a dash - in prose, and * marks.", "a dash - in prose, and * marks."),
            ("already (+ (* 1000 scc) (* -10 ceig)) stays",
             "already (+ (* 1000 scc) (* -10 ceig)) stays"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(show_in_text(text), expected)

    def test_show_in_text_is_idempotent(self):
        text = "best: + * 2 scc indeg, then * 5 path 0 0 3 0.4."
        self.assertEqual(show_in_text(show_in_text(text)), show_in_text(text))


class Errors(unittest.TestCase):
    def test_messages(self):
        for text, message in ERRORS:
            with self.subTest(text=text):
                with self.assertRaises(FormulaError) as ctx:
                    parse_sexpr(text)
                self.assertIn(message, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
