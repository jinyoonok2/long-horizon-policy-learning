import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import asdict
from navigation_opening.start_sampling import SamplingLimits
from tools.queue_navigation_generation import select_new,freeze,PROTOCOL_FIELDS
from navigation_opening.missions import digest
from navigation_opening.sequences.pilot import load
from navigation_opening.tests.test_generation_campaign import sources


class GenerationExtensionTests(unittest.TestCase):
    def test_all_prior_houses_are_excluded_regardless_of_outcome(self):
        rows=sources()
        plans=[dict(cases=[dict(case_id=f'train_{i:03d}',source=dict(house=i)) for i in [1,2,3,151,152]])]
        chosen,excluded,offset=select_new(rows,plans,per_instruction=100,seed=43)
        self.assertEqual(len(chosen),200);self.assertEqual(offset,153)
        self.assertEqual(len({r['house'] for r in chosen}),200)
        self.assertFalse({r['house'] for r in chosen}&set(excluded))
        altered=[dict(cases=[dict(c,full_chain_success=False) for c in plans[0]['cases']])]
        self.assertEqual(chosen,select_new(rows,altered,per_instruction=100,seed=43)[0])
        self.assertEqual(chosen,select_new(list(reversed(rows)),plans,per_instruction=100,seed=43)[0])
        inherited=[dict(plans[0],excluded_house_ids=[10,160])]
        next_selection,next_excluded,_=select_new(rows,inherited,per_instruction=100,seed=43)
        self.assertTrue({10,160}<=set(next_excluded))
        self.assertFalse({10,160}&{row['house'] for row in next_selection})

    def test_freeze_copies_exact_source_and_protocol_and_preserves_the_previous_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);assets=root/'sources/simulator';assets.mkdir(parents=True)
            inventory=root/'sources/demonstrations/molmobot/inventory/train_trajectories.jsonl'
            inventory.parent.mkdir(parents=True)
            inventory.write_text(''.join(json.dumps(row)+'\n' for row in sources()))
            old=root/'old';source=old/'source/navigation_opening';source.mkdir(parents=True)
            (source/'frozen.py').write_text('EXACT_OLD_EXECUTOR = True\n')
            protocol={key:None for key in PROTOCOL_FIELDS}
            protocol.update(source_repository='allenai/molmobot-data',source_revision='pinned',model_inference=False,
                sampling_limits=asdict(SamplingLimits()),sequence=['navigate','align','replay_opening'],
                door_physics_profile='native_datagen_seeded_door_joints_v1',endpoint_hold_steps=20)
            plan=dict(protocol,cases=[dict(case_id='train_199',index=0,seed=42,source=sources()[0])],
                run_kind='train_generation_campaign',source_split='train',assets=str(assets),
                inventory_sha256=digest(inventory),upstream={},source_sha256={'navigation_opening/frozen.py':digest(source/'frozen.py')})
            (old/'plan.json').write_text(json.dumps(plan));(old/'receipt.json').write_text(json.dumps({'plan_sha256':digest(old/'plan.json')}))
            old_hash=digest(old/'plan.json')
            run,new=freeze(old,[],root/'new',per_instruction=100,seed=43)
            self.assertEqual(new['cases'][0]['case_id'],'train_200')
            self.assertEqual(new['source_sha256'],plan['source_sha256'])
            self.assertTrue(all(new[key]==plan[key] for key in PROTOCOL_FIELDS))
            self.assertEqual(digest(old/'plan.json'),old_hash)
            self.assertEqual(len(load(run)[1]['cases']),200)
            self.assertEqual({c['source']['source_split'] for c in new['cases']},{'train'})
            with self.assertRaises(FileExistsError):freeze(old,[],run,per_instruction=100,seed=43)
