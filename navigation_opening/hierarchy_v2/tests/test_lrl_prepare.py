import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from navigation_opening.hierarchy_v2.lrl_prepare import PROFILE,boundaries,decision_specs,extract_video
from navigation_opening.hierarchy_v2.full_training import dataset_profile
from navigation_opening.hierarchy_v2.prepare import PROFILE as ORIGINAL_PROFILE


def scene():
    return dict(task_type='nav_to_door_opening',policy_dt_ms=100.,navigation_succeeded=True,
                policy_phases={'navigate':0,'final_align':1,'door_opening':2,'done':3,
                               'door_opening:navigate_to_door':4,'door_opening:reach_pre_grasp':6,
                               'door_opening:open_door':12,'door_opening:complete':16})


class LRLPreparationTests(unittest.TestCase):
    def test_outer_alignment_stays_nav_and_internal_approach_latches_open(self):
        phases=[0,0,1,1,4,0,0,0,0,0,6,12,12,12,16,3]
        facts=boundaries(scene(),phases,[False]*13+[True]*3)
        self.assertEqual(facts['opening'],4)
        self.assertEqual(facts['outer_alignment_frames'],2)
        self.assertEqual(facts['opener_interpolated_nav_tags'],5)
        specs={row['observation']:row for row in decision_specs(16,4,13)}
        self.assertEqual(specs[3]['target'],'continue')
        self.assertEqual(specs[3]['current_skill'],'navigate')
        self.assertEqual(specs[4]['target'],'open')
        self.assertEqual(specs[9]['current_skill'],'open')
        self.assertEqual(specs[9]['target'],'continue')
        self.assertEqual(specs[13]['target'],'finish')

    def test_door_open_before_handoff_is_quarantined(self):
        facts=boundaries(scene(),[0,0,1,4,6,12],[False,True,True,True,True,True])
        self.assertFalse(facts['eligible'])
        self.assertEqual(facts['reason'],'native_success_before_opening_handoff')

    def test_unknown_phase_or_sampling_rate_cannot_be_silently_mapped(self):
        with self.assertRaisesRegex(ValueError,'Unknown recorded phase'):
            boundaries(scene(),[0,999,4,12],[False,False,False,True])
        bad=scene();bad['policy_dt_ms']=50.
        with self.assertRaisesRegex(ValueError,'sampling interval'):
            boundaries(bad,[0,0,4,12],[False,False,False,True])

    def test_teacher_fallback_is_preserved_not_claimed_as_navigation_success(self):
        source=scene();source['navigation_succeeded']=False
        facts=boundaries(source,[0,0,4,12],[False,False,False,True])
        self.assertTrue(facts['eligible'])
        self.assertFalse(facts['teacher_navigation_succeeded'])

    def test_history_never_contains_the_current_or_future_command(self):
        specs=decision_specs(60,23,48)
        for row in specs:
            self.assertTrue(all(c['action_count']<row['observation'] for c in row['recent_commands']))
            self.assertLessEqual(row['observation'],48)
        opening=next(row for row in specs if row['target']=='open')
        self.assertFalse(any(c['command']=='open' for c in opening['recent_commands']))
        finish=next(row for row in specs if row['target']=='finish')
        self.assertFalse(any(c['command']=='finish' for c in finish['recent_commands']))

    def test_distinct_profile_must_be_explicit_and_old_profile_still_works(self):
        self.assertEqual(dataset_profile({'dataset_profile':PROFILE},{'profile':PROFILE}),PROFILE)
        self.assertEqual(dataset_profile({},{'profile':ORIGINAL_PROFILE}),ORIGINAL_PROFILE)
        with self.assertRaisesRegex(ValueError,'declared supervision profile'):
            dataset_profile({},{'profile':PROFILE})
        with self.assertRaisesRegex(ValueError,'declared supervision profile'):
            dataset_profile({'dataset_profile':'unreviewed'},{'profile':'unreviewed'})

    def test_selected_video_frames_are_aligned_and_wrong_length_is_rejected(self):
        import cv2
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);video=root/'frames.avi'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10.,(64,48))
            self.assertTrue(writer.isOpened())
            for i in range(12):writer.write(np.full((48,64,3),i*20,dtype=np.uint8))
            writer.release()
            images=extract_video({'path':str(video)},{0,5,11},12,root,'case','head_camera')
            self.assertEqual(len(images),3)
            for i in [0,5,11]:
                p=root/f'images/case/{i:06d}_head_camera.jpg'
                with Image.open(p) as image:self.assertAlmostEqual(float(np.asarray(image).mean()),i*20,delta=4)
            with self.assertRaisesRegex(ValueError,'count or sampling-rate mismatch'):
                extract_video({'path':str(video)},{0},13,root,'invalid','head_camera')


if __name__=='__main__':unittest.main()
