import unittest

import eval_mpdd as e


class EvaluationTests(unittest.TestCase):
    def test_class_and_label_for_both_layouts(self):
        for cls in e.CLASSES:
            for root in ('', 'mpdd/'):
                self.assertEqual(e.classify(root + cls + '/test_good/000.png'), cls)
                self.assertTrue(e.is_normal(root + cls + '/test_good/000.png'))
                self.assertTrue(e.is_normal(root + cls + '/test/good/000.png'))
                self.assertFalse(e.is_normal(root + cls + '/test/hole/000.png'))
        with self.assertRaises(ValueError):
            e.classify('mpdd/unknown/test_good/a.png')
        with self.assertRaises(ValueError):
            e.classify('bracket_black/tubes/test_good/a.png')
        with self.assertRaises(ValueError):
            e.is_normal('bracket_black/train_good/a.png')

    def test_questions_prompt_and_answer(self):
        qa = {'Question': 'Defect?', 'Answer': 'z', 'Options': {'z': 'Yes.', 'x': 'No.'}, 'type': 'Anomaly Detection'}
        question, answer, kind = e.questions({'conversation': [qa]})[0]
        self.assertEqual((answer, kind), ('A', 'Anomaly Detection'))
        self.assertEqual(question['text'], 'Question 1: Defect? \nA. Yes.\nB. No.\n')
        desc = e.descriptions()
        payload = e.make_payload('query', ['template'], 'tubes', question, 'direct', desc)[0]['content']
        self.assertEqual([x['image'] for x in payload if x['type'] == 'image'], ['template', 'query'])
        self.assertEqual(payload[6]['text'], desc['tubes'])
        self.assertEqual(e.parse_answer('Answer: B.', question['options']), ('B', True, True))
        self.assertEqual(e.parse_answer('Consider A.\nAnswer: B.', question['options']), ('B', False, True))
        self.assertEqual(e.parse_answer('unrecognized text', question['options']), (None, False, False))
        self.assertEqual(e.parse_answer('C', question['options']), (None, False, False))
        self.assertEqual(e.parse_answer('a', question['options']), (None, False, False))

    def test_balanced_metric_and_missing_groups(self):
        records = []
        for cls in e.CLASSES:
            for normal, prediction in ((True, 'A'), (True, None), (False, 'A')):
                records.append({'class': cls, 'normal': normal, 'question_type': 'Anomaly Detection', 'correct_answer': 'A', 'gpt_answer': prediction})
        rows = e.metrics(records)
        self.assertEqual(rows[0]['normal_accuracy'], 50)
        self.assertEqual(rows[0]['abnormal_accuracy'], 100)
        self.assertEqual(rows[-1]['Anomaly Detection'], 75)
        self.assertIsNone(e.metrics(records[:-1])[-1]['Anomaly Detection'])


if __name__ == '__main__':
    unittest.main()
