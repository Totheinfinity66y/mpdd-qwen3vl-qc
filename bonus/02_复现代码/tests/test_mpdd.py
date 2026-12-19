import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import json
import unittest
from mpdd import grounded, parse, reward, make_rows, stratify, DATA, read, canonical, STYLES
from report import check, metrics


class Contract(unittest.TestCase):
    def test_grounded(self):
        from mpdd import region
        self.assertEqual(region("left-center"), region("middle-left"))
        self.assertNotEqual(region("middle-right"), region("middle-center"))
        for style in STYLES[1:]:
            train, _ = make_rows(style=style)
            for row in train:
                t, y = row["target"], row["label"]
                self.assertAlmostEqual(grounded(t,y,style,t), 1.35 if y=="A" else 1.1)
            t = "The upper-left region differs. Answer: A."
            self.assertEqual(grounded("lower-left " + t,"A",style,t),1.1)
            self.assertEqual(grounded(t,"B",style,t),-1)
            self.assertEqual(grounded(t+" Answer: B.","A",style,t),-1.2)
        self.assertEqual(grounded("Answer: A.","A","direct","Answer: A."),1.1)

    def test_reasoning(self):
        for style in STYLES[1:]:
            good = "The surface appears intact. Answer: B."
            self.assertIsNone(parse(good))
            self.assertEqual(parse(good, style), "B")
            self.assertEqual(reward(good, "B", style=style), 1.1)
            self.assertEqual(reward(good, "A", style=style), -1)
            self.assertEqual(reward("B", "B", style=style), 1)
            self.assertFalse(canonical("Answer: B.", style))
            for bad in ("Answer: A. Answer: B.", "Explanation. Answer: A/B",
                        "Explanation. Answer: C.", "Answer: B. Maybe A", "No visible defect."):
                self.assertIsNone(parse(bad, style))

    def test_styles(self):
        original, holdout = make_rows()
        def ids(rows):
            return [(r["uid"],r["reference"],r["label"]) for r in rows]
        for style in STYLES[1:]:
            train, test = make_rows(style=style)
            self.assertEqual(ids(original), ids(train))
            self.assertEqual(ids(holdout), ids(test))
            self.assertTrue(all(canonical(r["target"], style) for r in train))
            self.assertTrue(all("target" not in r for r in test))
            answers = DATA.parent / "deliverables/results" / ("ft-"+style.replace("_","-")+"-reasoning") / "answers.json"
            if answers.exists():
                rows = json.loads(read(answers))
                self.assertEqual([parse(x["response"],style) for x in rows],[x["gpt_answer"] for x in rows])

    def test_parse(self):
        for text in ("Answer: A.", "a", "A.", " Answer: A\n"):
            self.assertEqual(parse(text), "A")
        for bad in ("", "Answer: B. Answer: A.", "A/B", "Answer: C.", "No visible defect. A", "A or B"):
            self.assertIsNone(parse(bad))
        self.assertEqual(parse("B."), "B")

    def test_rewards(self):
        for y in "AB":
            other = "A" if y == "B" else "B"
            self.assertEqual(reward("Answer: " + y + ".", y), 1.1)
            self.assertEqual(reward(y, y), 1)
            self.assertEqual(reward(other, y), -1)
            self.assertEqual(reward("", y), -1.2)
            self.assertEqual(reward("", y, "label"), -1)
            self.assertEqual(reward("Answer: " + y + ".", y, "label"), 1)
        with self.assertRaises(ValueError):
            reward("A", "unknown")

    def test_split(self):
        train, test = make_rows()
        self.assertEqual((len(train), len(test)), (1055, 291))
        self.assertFalse({r["uid"] for r in test} & {r["uid"] for r in train})
        self.assertEqual(sum(r["label"]=="A" for r in test), 115)
        self.assertEqual(len(stratify(train, 8, 42)), 96)
        self.assertEqual(len(stratify(test, 6, 42)), 72)
        for r in train+test:
            self.assertNotEqual(r["uid"], r["reference"])
            self.assertIn("/train_good/", r["reference"])
            self.assertEqual(r["text"].count("<image>"), 2)
            self.assertNotIn("Answer: ", r["text"])
        samples = json.loads(read(DATA/"samples/samples.json"))
        self.assertTrue({x["source_image_path"][5:] for x in samples} <= {r["uid"] for r in test})

    def test_scores(self):
        _, test = make_rows()
        rows = [dict(image=x["uid"], correct_answer=x["label"], response="A", gpt_answer="A",
                     format_valid=True) for x in test]
        self.assertEqual(metrics("always A", rows)[0]["macro_balanced"], 50)
        check(rows, test)
        with self.assertRaises(ValueError):
            check(rows[:-1]+rows[:1], test)
        rows[0].update(response="", gpt_answer=None, format_valid=False)
        self.assertEqual(metrics("one invalid", rows)[0]["invalid"], 1)


if __name__ == "__main__":
    unittest.main()
