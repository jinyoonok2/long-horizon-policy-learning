import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import h5py
import numpy as np

from navigation_opening.hierarchy_v2.prepare import decision_specs,freeze,export_episode
from navigation_opening.hierarchy_v2.full_training import Recipe,epoch_orders
from navigation_opening.recording import write_value
from navigation_opening.hierarchy_v2.observations import CAMERAS,JOINTS
from navigation_opening.missions import digest


def steps():
    return [dict(kind='navigate',success=True),dict(kind='align',success=True,
        metrics=dict(stable_frames=5,tolerances=dict(stable_frames=5))),dict(kind='replay_opening',success=True)]


class DecisionExportTests(unittest.TestCase):
    def test_control_targets_have_causal_command_history_and_no_premature_finish(self):
        skills=['navigate']*11+['align']*2+['replay_opening']*8
        success=[False]*21+[True]
        rows=decision_specs(skills,success,steps())
        labels={r['observation']:r for r in rows}
        self.assertEqual(labels[0]['target'],'navigate')
        self.assertEqual(labels[13]['target'],'open')
        self.assertEqual(labels[13]['current_skill'],'navigate')
        self.assertEqual(labels[18]['current_skill'],'open')
        self.assertEqual(labels[18]['skill_action_count'],5)
        self.assertEqual(labels[20]['target'],'continue')
        self.assertEqual(labels[21]['target'],'finish')
        self.assertEqual([r['observation'] for r in rows if r['target']=='finish'],[21])
        for r in rows:
            self.assertTrue(all(c['action_count']<r['observation'] for c in r['recent_commands']))
            self.assertLessEqual(len(r['recent_commands']),8)

    def test_failed_terminal_is_not_finish_or_automatic_stop(self):
        skills=['navigate']*10+['align']*5+['replay_opening']*10
        rows=decision_specs(skills,[False]*26,steps())
        self.assertFalse(any(r['target'] in ('finish','stop') for r in rows))
        self.assertNotIn(25,[r['observation'] for r in rows])
        nav=decision_specs(['navigate']*11,[False]*12,[dict(kind='navigate',success=False)])
        self.assertEqual([r['target'] for r in nav],['navigate','continue','continue'])

    def test_open_requires_successful_stable_physical_alignment(self):
        skills=['navigate']*5+['align']*5+['replay_opening']*5
        bad=steps();bad[1]['success']=False
        with self.assertRaises(ValueError):decision_specs(skills,[False]*16,bad)
        bad=steps();bad[1]['metrics']['stable_frames']=2
        with self.assertRaises(ValueError):decision_specs(skills,[False]*16,bad)
        with self.assertRaises(ValueError):decision_specs(['navigate','replay_opening','navigate'],[False]*4,steps())

    def test_success_before_manipulation_and_bad_score_alignment_are_rejected(self):
        with self.assertRaises(ValueError):decision_specs(['navigate']*5,[False]*4,steps())
        with self.assertRaises(ValueError):decision_specs(['navigate']*5,[False]*5+[True],steps())

    def test_full_training_visits_every_example_twice_with_bounded_boundaries(self):
        rows=[dict(target=dict(command=c)) for c in ['continue']*20+['navigate','open','finish']]
        recipe=Recipe();orders=epoch_orders(rows,recipe)
        self.assertEqual(len(orders),2)
        self.assertEqual(orders,epoch_orders(rows,recipe))
        self.assertNotEqual(orders[0],orders[1])
        for order in orders:
            self.assertEqual(set(order),set(range(len(rows))))
            self.assertEqual(order.count(0),1)
            self.assertEqual(order.count(20),1)
            self.assertEqual(order.count(21),4)
            self.assertEqual(order.count(22),4)
        with self.assertRaises(ValueError):replace(recipe,epochs=0)

    def test_freeze_keeps_original_development_and_selects_before_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parent=root/'parent';parent.mkdir()
            original=[dict(house=1,partition='development'),dict(house=2,partition='train')]
            (parent/'split.json').write_text(json.dumps(dict(cases=original)))
            (parent/'receipt.json').write_text(json.dumps(dict(split_sha256=digest(parent/'split.json'))))
            run=root/'run';run.mkdir();cases=[]
            for house in range(1,51):
                instruction='Push the door open' if house%2 else 'Pull the door open'
                cases.append(dict(case_id=f'case_{house}',source=dict(house=house,source_split='train',task_description=instruction)))
            (run/'plan.json').write_text(json.dumps(dict(source_split='train',cases=cases)))
            value=freeze([run],parent/'split.json',root/'out')
            partitions={r['house']:r['partition'] for r in value['cases']}
            self.assertEqual(partitions[1],'development');self.assertEqual(partitions[2],'train')
            self.assertTrue(value['split_selected_before_outcomes'])
            self.assertFalse(value['official_val_used'])
            with self.assertRaises(FileExistsError):freeze([run],parent/'split.json',root/'out')

    def test_success_only_selection_filters_outcomes_without_changing_house_assignments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parent=root/'parent';parent.mkdir()
            (parent/'split.json').write_text(json.dumps(dict(cases=[dict(house=1,partition='development'),dict(house=2,partition='train')])))
            (parent/'receipt.json').write_text(json.dumps(dict(split_sha256=digest(parent/'split.json'))))
            run=root/'run';run.mkdir();cases=[]
            for house in range(1,51):
                instruction='Push the door open' if house%2 else 'Pull the door open'
                case_id=f'case_{house}'
                cases.append(dict(case_id=case_id,source=dict(house=house,source_split='train',task_description=instruction)))
                folder=run/'episodes'/case_id;folder.mkdir(parents=True)
                state='execution_error' if house==49 else 'complete'
                (folder/'status.json').write_text(json.dumps(dict(state=state)))
                (folder/'result.json').write_text(json.dumps(dict(full_chain_success=house%3!=0)))
            (run/'plan.json').write_text(json.dumps(dict(source_split='train',cases=cases)))
            all_cases=freeze([run],parent/'split.json',root/'all')
            successes=freeze([run],root/'all/split.json',root/'success',successful_only=True)
            self.assertEqual(successes['expected_selected_recordings'],33)
            self.assertEqual(len(successes['excluded_cases']),17)
            self.assertTrue(successes['outcome_filter_applied'])
            self.assertEqual(successes['case_selection'],'successful_missions_only')
            old={r['house']:r['partition'] for r in all_cases['cases']}
            for case in successes['cases']:
                self.assertEqual(case['partition'],old[case['house']])
                self.assertNotEqual(case['house']%3,0)
                self.assertNotEqual(case['house'],49)
                self.assertTrue(case['expected_success'])
                self.assertEqual(case['selected_result_sha256'],digest(run/'episodes'/case['case_id']/'result.json'))
            self.assertEqual(len(successes['house_assignments_before_outcome_filter']),50)

    def test_success_only_export_rejects_a_failed_or_changed_selection_before_reading_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'run/episodes/case';folder.mkdir(parents=True)
            (folder/'status.json').write_text('{"state":"complete"}')
            result=folder/'result.json';result.write_text('{"full_chain_success":false}')
            case=dict(run=str(root/'run'),case_id='case',house=1,partition='train',expected_success=True,
                selected_result_sha256=digest(result))
            with self.assertRaisesRegex(ValueError,'Selected successful outcome changed'):
                export_episode(case,root/'output')
            result.write_text('{"full_chain_success":true}')
            with self.assertRaisesRegex(ValueError,'Selected successful outcome changed'):
                export_episode(case,root/'output')
            (folder/'status.json').write_text('{"state":"execution_error"}')
            with self.assertRaisesRegex(ValueError,'no longer complete'):
                export_episode(case,root/'output')
            self.assertFalse((root/'output').exists())

    def test_export_keeps_scores_out_of_public_inputs_and_preserves_near_finish_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'run/episodes/case/mission';folder.mkdir(parents=True)
            output=root/'out';output.mkdir()
            skills=['navigate']*5+['align']*5+['replay_opening']*5
            outcome=dict(success=True,steps=steps())
            result=dict(full_chain_success=True)
            (folder.parent/'status.json').write_text('{"state":"complete"}')
            (folder.parent/'result.json').write_text(json.dumps(result))
            with h5py.File(folder/'trajectory.h5','w') as file:
                file.attrs.update(complete=True,metadata_json=json.dumps(dict(source=dict(house=1,source_split='train'))),
                    outcome_json=json.dumps(outcome))
                obs=file.create_group('observations');ts=file.create_group('transitions')
                for i in range(16):
                    node=obs.create_group(f'{i:06d}')
                    inputs={camera:np.full((4,6,3),i,dtype=np.uint8) for camera in CAMERAS}
                    inputs.update(qpos={name:np.array([float(i)]) for name in JOINTS},policy_phase='SECRET_PHASE',
                        robot_base_pose=np.array([123,456,789]))
                    write_value(node,'inputs',inputs)
                    write_value(node,'scoring',dict(native_opening_success=i==15,opening_fraction=i/15))
                    if i<15:ts.create_group(f'{i:06d}').attrs.update(skill=skills[i],from_observation=i,to_observation=i+1)
            case=dict(run=str(root/'run'),case_id='case',house=1,partition='train',instruction='Push the door open',source_identity={})
            report=export_episode(case,output)
            rows=[json.loads(line) for line in (output/report['index']).read_text().splitlines()]
            self.assertTrue(report['success'])
            self.assertEqual([r['observation'] for r in rows if r['target']['command']=='finish'],[15])
            self.assertEqual(next(r for r in rows if r['observation']==14)['target']['command'],'continue')
            self.assertFalse(any('SECRET' in json.dumps(r['inputs']) or 'native_opening_success' in json.dumps(r['inputs']) for r in rows))
            for row in rows:
                self.assertEqual(set(row['inputs']['observation_history'][-1]['cameras']),set(CAMERAS))
                self.assertFalse(row['provenance']['live_molmobot_readiness_validated'])


if __name__=='__main__':unittest.main()
