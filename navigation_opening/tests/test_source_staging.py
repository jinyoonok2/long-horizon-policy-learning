import hashlib
import h5py
import numpy as np
import io
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace as NS
import unittest

import zstandard

from tools.stage_rby1_manipulation import check_response,extract,house_packages,read_validity_mask


class SourceStagingTests(unittest.TestCase):
    def package(self,root,name,data=b'actual source bytes',kind=None):
        buffer=io.BytesIO()
        with tarfile.open(fileobj=buffer,mode='w') as archive:
            member=tarfile.TarInfo(name)
            if kind is not None:member.type=kind;member.linkname='outside'
            else:member.size=len(data)
            archive.addfile(member,None if kind else io.BytesIO(data))
        path=root/'archive.tar.zst';path.write_bytes(zstandard.ZstdCompressor().compress(buffer.getvalue()));return path

    def test_exact_range_required(self):
        good=NS(status_code=206,headers={'Content-Range':'bytes 100-119/500'},raise_for_status=lambda:None)
        check_response(good,100,20)
        for status,header in [(200,'bytes 100-119/500'),(206,'bytes 0-19/500')]:
            with self.assertRaises(ValueError):check_response(NS(status_code=status,headers={'Content-Range':header},raise_for_status=lambda:None),100,20)

    def test_extract_records_hash_and_exact_payload_without_retaining_archive_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);archive=self.package(root,'house_7/recording.h5')
            files=extract(archive,root/'staging',7,1000)
            self.assertEqual((root/'staging/house_7/recording.h5').read_bytes(),b'actual source bytes')
            self.assertEqual(files,[dict(path='house_7/recording.h5',bytes=19,sha256=hashlib.sha256(b'actual source bytes').hexdigest())])

    def test_extract_rejects_traversal_wrong_house_and_archive_links(self):
        for name,kind in [('../escape',None),('/absolute',None),('house_8/file',None),('house_7/link',tarfile.SYMTYPE),('house_7/link',tarfile.LNKTYPE)]:
            with self.subTest(name=name,kind=kind),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);archive=self.package(root,name,kind=kind)
                with self.assertRaises(ValueError):extract(archive,root/'staging',7,1000)
                self.assertFalse((root/'escape').exists())

    def test_extract_rejects_advertised_size_overrun(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);archive=self.package(root,'house_7/file')
            with self.assertRaises(ValueError):extract(archive,root/'staging',7,2)

    def test_metadata_groups_all_parts_without_success_selection(self):
        base=dict(shard_id=0,offset=512,size=100,inflated_size=200,part=0)
        rows=[dict(base,path='RBY1PickDataGenConfig_house_7.tar.zst'),dict(base,path='RBY1PickDataGenConfig_house_7.tar.zst',part=1),dict(base,path='RBY1PickDataGenConfig_cache.tar.zst')]
        groups=house_packages(rows,'RBY1PickDataGenConfig')
        self.assertEqual(set(groups),{7});self.assertEqual([x['part'] for x in groups[7]],[0,1])
        with self.assertRaises(ValueError):house_packages([dict(rows[0],offset=-1)],'RBY1PickDataGenConfig')

    def test_released_mask_spelling_and_legacy_alias_remain_distinct_from_unknown(self):
        for key in ('valid_traj_mask','valid_trajectory_mask'):
            with self.subTest(key=key),tempfile.TemporaryDirectory() as folder:
                with h5py.File(Path(folder)/'source.h5','w') as source:
                    self.assertIsNone(read_validity_mask(source))
                    source.create_dataset(key,data=[True,False])
                    np.testing.assert_array_equal(read_validity_mask(source),[True,False])

    def test_conflicting_mask_aliases_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with h5py.File(Path(folder)/'source.h5','w') as source:
                source.create_dataset('valid_traj_mask',data=[True])
                source.create_dataset('valid_trajectory_mask',data=[False])
                with self.assertRaises(ValueError):read_validity_mask(source)


if __name__=='__main__':unittest.main()
