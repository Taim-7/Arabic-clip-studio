"""Checks the offline report with invented timings and cuts, not user media."""
from pathlib import Path
import json
import shutil
import subprocess
import tempfile
import unittest

from bench_backend import PROFILES, on_ac
from bench_report import power_summary


class ComparisonTests(unittest.TestCase):
    def test_four_billion_profiles_are_distinct(self):
        self.assertTrue(PROFILES['qwen4']['think'])
        self.assertFalse(PROFILES['qwen4-off']['think'])
        self.assertNotEqual(PROFILES['qwen4-off']['model'],PROFILES['qwen3-instruct']['model'])
        self.assertIn(on_ac(),(None,True,False))

    def test_power_needs_positive_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertEqual(power_summary(folder),'unknown')
            file = folder/'device-samples.jsonl'
            for values,expected in [([True,True],'ac'),([False,True],'battery'),
                                    ([None,True],'unknown'),([], 'unknown')]:
                file.write_text('\n'.join(json.dumps(dict(on_ac=x)) for x in values))
                self.assertEqual(power_summary(folder),expected)
            file.write_text('{')
            self.assertEqual(power_summary(folder),'unknown')

    @unittest.skipUnless(shutil.which('node'),'Requires Node.js')
    def test_ties_ignore_speed_and_incomplete_runs_do_not_rank(self):
        text = Path(__file__).with_name('review.html').read_text(encoding='utf8')
        function = text[text.index('function ranking()'):text.index('if (clips.length) {',text.index('function ranking()'))]
        code = """
const assert = require('node:assert/strict');
const rows = [], byId = id => ({checked:true,replaceChildren(){rows.splice(0)},append(tr){rows.push(tr.cells)}});
const document = {createElement(){ return {cells:[],append(td){this.cells.push(td.textContent)}}}};
const recordings = new Map([['one',{}]]);
const ratings = {a:{verdict:'correct'}, b:{verdict:'correct'}, c:{verdict:'unusable'}};
function model(profile, clips, secs, state='done', power='ac') {
 return {profile, name:profile, runs:[{state, seconds:secs, recording_id:'one', power, clips}]};
}
const elapsed = seconds => seconds+' sec';
const data = {profiles:[model('qwen9',['a'],300), model('small',['a'],6,'done','battery'),
 model('partial',['a','b'],2,'partial'), model('strong',['a','b'],888),
 model('mixed',['a','c'],4), model('unrated',['a','unseen'],2)]};
ranking();
assert.deepEqual(rows.map(cells => cells[0]), ['1','2','2','3','—','—']);
assert.equal(rows[0][1],'strong');
assert.equal(rows[1][1],'qwen9');
assert.equal(rows[2][4],'6 sec · battery observed');
assert.equal(rows[3][3],'0 / 1');
        """
        subprocess.run(['node','-'],input=function+'\n'+code,check=True,text=True)


if __name__ == '__main__':
    unittest.main()
