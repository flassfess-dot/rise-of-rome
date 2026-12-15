"""Bound the temporary triangle index without losing global sample numbers."""
from unittest.mock import patch
import unittest
import torch

import refine_contact as contact


class ContactBatchTests(unittest.TestCase):
    def test_chunk_allocation(self):
        for t,nf in [(480,23000),(720,136790),(960,110000)]:
            parts=list(contact.contact_batches(t,nf))
            self.assertEqual(len(parts)>1,nf>23000)
            self.assertEqual(list(range(t)),[n for part in parts for n in range(part.start,part.stop)])
            size=4*(11*nf+(1<<(nf*2-1).bit_length()))
            self.assertLessEqual(max(part.stop-part.start for part in parts)*size,768*1024**2)
        self.assertEqual(list(contact.contact_batches(3,10,1)),[slice(0,1),slice(1,2),slice(2,3)])
        with self.assertRaises(ValueError):contact.contact_batches(0,2)

    def test_respect_capacity_across_chunks(self):
        pts=torch.zeros((11,5,3))
        pts[[0,5,6,9],0,0]=1
        faces=torch.zeros((2,3),dtype=torch.int32)
        blocks=list(contact.contact_batches(len(pts),2,3*4*26))
        self.assertEqual([x.start for x in blocks],[0,3,6,9])

        def fake(k,part,tri,free):
            indices=torch.nonzero(part[:,0,0]>0)[:,0]
            if len(indices)>free:raise RuntimeError("Too many contacts")
            return torch.stack((indices,indices*0,indices*0+1),1)
        with patch.object(contact,"contact_batches",return_value=blocks),patch.object(contact,"detect_block",fake):
            result=contact.detect(None,pts,faces,4)
            self.assertEqual(result[:,0].tolist(),[0,5,6,9])
            self.assertEqual(contact.detect(None,pts*0,faces).shape,(0,3))
            with self.assertRaises(RuntimeError):contact.detect(None,pts,faces,3)
            with self.assertRaises(ValueError):contact.detect(None,pts,faces.long())


if __name__=="__main__":
    unittest.main()