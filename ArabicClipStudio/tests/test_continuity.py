"""Portable regressions. All sample speech here is invented."""
import unittest
from unittest.mock import patch

from common import settings, remote_model
import continuity
from continuity import Continuity
import source_inventory
import source_passage_search as search
from cut_decisions import conforms


def cues(*text):
    return [dict(start=i*5., end=i*5.+4.9, text=t) for i,t in enumerate(text)]


class ContinuityTests(unittest.TestCase):
    def test_qualification_is_a_dependency_at_either_edge(self):
        screen = Continuity(cues('هل يمكن نقل الشتلة؟', 'يمكنك نقلها.',
                                 'ولكن بشرط ألا تتلف الجذور.', 'هذه هي الطريقة.'))
        self.assertEqual(screen.inspect(0,1)['reasons'],['complete_end'])
        self.assertEqual(screen.inspect(2,3)['reasons'],['complete_start'])
        self.assertIsNone(screen.inspect(0,3))
        self.assertEqual(list(screen.bridges({(0,1),(2,3)})),[(0,3)])

    def test_caller_clarification_is_not_the_actual_reply(self):
        rows = cues('هل أسافر بالقطار؟', 'أتسافر وحدك', 'أم مع عائلتك؟',
                    'نحن أربعة.', 'الأفضل حجز مقاعد متجاورة.')
        screen = Continuity(rows)
        self.assertTrue(screen.alternative(2))
        self.assertIsNotNone(screen.inspect(0,1))
        self.assertIsNotNone(screen.inspect(2,4))
        self.assertIsNone(screen.inspect(0,4))
        self.assertEqual(list(screen.bridges({(0,1),(2,4)})),[(0,4)])

    def test_independent_turns_are_not_glued_together(self):
        screen = Continuity(cues('هل المنظار جاهز؟', 'نعم، فحصته اليوم.',
                                 'سؤال آخر: من يستقبل الزوار؟', 'المشرف في المدخل.'))
        self.assertEqual(screen.turns,[2])
        self.assertEqual(screen.inspect(0,3)['replacements'],[(0,1),(2,3)])
        self.assertIsNone(screen.inspect(0,1))
        self.assertIsNone(screen.inspect(2,3))
        self.assertFalse(list(screen.bridges({(0,1),(2,3)})))

    def test_one_indivisible_topic_wins_over_fragments(self):
        whole,left,right = [dict(unit_start=a,unit_end=b) for a,b in [(0,8),(0,4),(5,8)]]
        self.assertIs(continuity.overlap_order([left,whole,right],[])[0],whole)
        self.assertIs(continuity.overlap_order([whole,right,left],[5])[-1],whole)
        self.assertIs(continuity.overlap_order([whole,left],[5])[0],whole)

    def test_speaker_label_not_a_new_issue(self):
        rows = cues('المتحدث 1: خرج المسافر في الصباح.', 'المتحدث 2: انقطع المطر.',
                    'المتحدث 1: فوصل في الموعد.')
        self.assertIsNone(Continuity(rows).inspect(0,2))
        self.assertIn('المتحدث 2:', rows[1]['text'])

    def test_transition_is_not_a_reason_to_split_inside_an_srt_cue(self):
        rows = cues('السائل: كيف أقسم وقتي؟', 'ابدأ بمهمة واحدة.',
                    'المقدم: والآن موضوع جديد، مواعيد المدرسة.', 'تبدأ في الثامنة.')
        screen = Continuity(rows)
        self.assertEqual(screen.turns,[2])
        self.assertEqual(screen.inspect(0,3)['replacements'],[(0,1),(2,3)])
        self.assertEqual(rows[2]['start'],10.)

    def test_two_parts_of_one_explanation(self):
        rows = cues('أما الجزء الأول فهو عن الإضاءة.', 'افتح الستارة.',
                    'وأما الجزء الثاني فهو عن الظلال.', 'ضع العاكس قرب النافذة.')
        self.assertEqual(Continuity(rows).inspect(0,1)['reasons'],['complete_end'])
        self.assertIsNone(Continuity(rows).inspect(0,3))

    def test_do_not_merge_across_recording_break(self):
        rows = cues('القول الأول.', 'القول الثاني.', 'إلا إذا هطل المطر.', 'وهذا هو الاستثناء.')
        for item in rows[2:]:
            item['start']+=21
            item['end']+=21
        self.assertFalse(list(Continuity(rows).bridges({(0,1),(2,3)})))

    def test_no_ceremonial_exchange(self):
        rows = cues('بارك الله فيك.', 'جزاك الله خيرا.')
        self.assertEqual(Continuity(rows).inspect(0,1)['reasons'],['low_usefulness'])

    def test_local_model_only(self):
        for name in ('example:cloud','example:7b-cloud', 'example:Cloud'):
            with self.assertRaises(ValueError):
                settings(dict(ollama=name))
        self.assertTrue(remote_model('alias',dict(remote_host='upstream')))
        self.assertTrue(remote_model('alias',dict(remote_model='remote')))
        self.assertFalse(remote_model('test:4b',dict(details={})))

    def test_custom_cap_is_not_the_short_post_filter(self):
        self.assertNotIn('automatic_limit',settings({}))
        limited = settings(dict(automatic_limit=92))
        self.assertEqual(limited['max_length'],180)
        self.assertEqual(limited['automatic_limit'],92)
        for limit in (4,900.1,3.1,60.5,901,float('nan')):
            with self.assertRaises(ValueError):
                settings(dict(automatic_limit=limit))

    def test_schema_has_real_row_ids_and_bounded_end(self):
        rows = cues('قال: "هذا اقتباس".', 'السؤال.', 'الجواب.', 'القيد.', 'بعده.')
        prompt,schema = continuity.map_request(rows,0,1,3,4)
        self.assertIn('CONTEXT AFTER',prompt)
        self.assertIn(r'\"هذا اقتباس\"',prompt)
        valid = dict(first='1',reply='3',last='4')
        self.assertTrue(conforms(dict(passages=[valid]),schema))
        self.assertTrue(conforms(dict(passages=[]),schema))
        for bad in (dict(valid,last='5'),dict(valid,reply='99'),dict(valid,last='1')):
            self.assertFalse(conforms(dict(passages=[bad]),schema))
        self.assertTrue(continuity.ordered(valid))
        for d in (dict(valid,reply='0'),dict(valid,reply='5'),dict(valid,first='4'),{},None):
            self.assertFalse(continuity.ordered(d))

    def test_missing_inventory_is_not_an_empty_success(self):
        rows = cues('حضر التلاميذ.', 'جلسوا.', 'فتحوا الدفاتر.', 'بدأ الرسم.')
        report = dict(windows=[])
        with patch.object(source_inventory,'_read',return_value=None):
            self.assertFalse(source_inventory.find_starts(rows,len(rows),search._clocks(rows),0,
                None,lambda *_:True,lambda *_:None,report,connected=True))
        self.assertEqual([x['outcome'] for x in report['windows']],['unread','unread'])

    def test_reread_only_disputed_windows(self):
        inspect = lambda a,b: None
        self.assertFalse(continuity.uncertain([(1,2),(3,4)],inspect))
        self.assertTrue(continuity.uncertain([(1,2),(2,5)],inspect))
        self.assertTrue(continuity.uncertain([],inspect))
        self.assertTrue(continuity.uncertain([(1,3)],lambda a,b:'missing condition'))

    def test_empty_discovery_and_malformed_reread_never_force_a_cut(self):
        rows = cues('مقدمة اليوم.', 'لدينا استراحة.', 'نعود لاحقا.')
        for extra,misses in ((dict(passages=[]),0), (dict(passages=[dict(first='3',reply='1',last='2')]),1)):
            def generate(prompt,schema,tokens):
                if 'starts' in schema['properties']:
                    return dict(starts=[])
                if 'reply' in schema['properties']['passages']['items']['properties']:
                    return extra
                return dict(passages=[])
            report={}
            clips=search.search(rows,3,15,dict(min_length=5,max_length=60),
                generate,lambda *_: True,lambda *_:None,report,lambda *_:None,lambda *_:False,
                posting_lengths=(20,180),quality_checks=True,connected=True,check_scope=True,
                recover_discovery=True)
            self.assertEqual(clips,[])
            self.assertEqual(report['continuity']['extra_reads'],1)
            self.assertEqual(report['continuity']['extra_unread'],misses)
            self.assertEqual(report['incomplete'],misses)


if __name__ == '__main__':
    unittest.main()
