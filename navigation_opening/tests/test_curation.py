import json
import os
from pathlib import Path
import tempfile
import unittest

import h5py

from navigation_opening.curation import build,validate_clean
from navigation_opening.hierarchy_v2.prepare import freeze
from navigation_opening.missions import digest


def fixture(root):
    run=root/'original';run.mkdir();cases=[];summaries=[]
    for house,success in [(1,True),(2,True),(3,False)]:
        case_id=f'case_{house}'
        instruction='Push the door open'
        cases.append(dict(case_id=case_id,source=dict(house=house,source_split='train',task_description=instruction)))
        summaries.append(dict(case_id=case_id,house=house,instruction=instruction,state='complete',full_chain_success=success))
        folder=run/'episodes'/case_id;folder.mkdir(parents=True)
        (folder/'status.json').write_text('{"state":"complete"}')
        (folder/'result.json').write_text(json.dumps(dict(full_chain_success=success)))
        if success:
            (folder/'mission').mkdir()
            with h5py.File(folder/'mission/trajectory.h5','w') as file:
                file.attrs.update(complete=True,metadata_json=json.dumps(dict(source=dict(house=house,source_split='train'))),
                    outcome_json='{"success":true}')
                obs=file.create_group('observations');obs.create_group('000000')
                end=obs.create_group('000001');end.create_dataset('scoring/native_opening_success',data=True)
                file.create_group('transitions').create_group('000000')
    (run/'plan.json').write_text(json.dumps(dict(source_split='train',cases=cases)))
    (run/'summary.json').write_text(json.dumps(dict(cases=summaries)))
    parent=root/'parent';parent.mkdir()
    (parent/'split.json').write_text(json.dumps(dict(cases=[dict(case_id=f'case_{i}',house=i,
        partition='development' if i==2 else 'train') for i in (1,2,3)])))
    (parent/'receipt.json').write_text(json.dumps(dict(split_sha256=digest(parent/'split.json'))))
    return run,parent/'split.json'


class SuccessCorpusTests(unittest.TestCase):
    def test_clean_corpus_contains_only_successes_and_keeps_all_outcomes_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,split=fixture(root)
            clean,history=root/'clean',root/'history'
            manifest=build([run],split,clean,history,expected_successes=2,expected_attempts=3)
            self.assertEqual(manifest['recordings'],2)
            self.assertEqual(manifest['partitions'],dict(train=1,development=1))
            self.assertEqual({p.name for p in (clean/'episodes').iterdir()},{'case_1','case_2'})
            attempts=[json.loads(x) for x in (history/'attempts.jsonl').read_text().splitlines()]
            self.assertEqual(len(attempts),3)
            self.assertEqual(sum(c['outcome_category']=='success' for c in attempts),2)
            original=run/'episodes/case_1/mission/trajectory.h5'
            linked=clean/'episodes/case_1/mission/trajectory.h5'
            self.assertTrue(os.path.samefile(original,linked))
            self.assertEqual(manifest['additional_trajectory_bytes'],0)
            self.assertFalse(json.loads((run/'episodes/case_3/result.json').read_text())['full_chain_success'])
            validate_clean(clean)
            with self.assertRaises(FileExistsError):build([run],split,clean,history,expected_successes=2,expected_attempts=3)

    def test_preparation_is_bound_to_clean_paths_with_the_same_house_assignments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,split=fixture(root);clean=root/'clean'
            build([run],split,clean,root/'history',expected_successes=2,expected_attempts=3)
            plan=freeze([run],split,root/'prepared',successful_only=True,clean_recordings=clean)
            self.assertEqual(plan['clean_recordings'],str(clean))
            self.assertEqual(plan['expected_selected_recordings'],2)
            self.assertEqual({c['case_id'] for c in plan['cases']},{'case_1','case_2'})
            for case in plan['cases']:
                self.assertTrue(Path(case['recording_directory']).is_relative_to(clean))
                self.assertTrue(case['expected_success'])

    def test_nfs_client_local_device_numbers_do_not_change_corpus_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,split=fixture(root);clean=root/'clean'
            build([run],split,clean,root/'history',expected_successes=2,expected_attempts=3)
            path=clean/'manifest.json';manifest=json.loads(path.read_text())
            for case in manifest['cases']:
                case['recording_identity']['device']+=1000
                case['recording_identity']['inode']+=1000
            path.write_text(json.dumps(manifest))
            receipt=json.loads((clean/'receipt.json').read_text());receipt['manifest_sha256']=digest(path)
            (clean/'receipt.json').write_text(json.dumps(receipt))
            validate_clean(clean)

    def test_unexpected_episode_or_changed_outcome_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,split=fixture(root);clean=root/'clean'
            build([run],split,clean,root/'history',expected_successes=2,expected_attempts=3)
            extra=clean/'episodes/extra';extra.mkdir()
            with self.assertRaisesRegex(ValueError,'Unexpected episode'):validate_clean(clean)
            extra.rmdir()
            (clean/'episodes/case_1/result.json').write_text('{"full_chain_success":false}')
            with self.assertRaisesRegex(ValueError,'Failed or changed'):validate_clean(clean)


if __name__=='__main__':unittest.main()
