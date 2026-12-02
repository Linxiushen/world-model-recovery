import unittest
import numpy as np
import torch
from wm_recovery.planning import LatentCEM, prediction_residual


class ToyModel:
    device='cpu';frameskip=5;num_hist=3
    def predict_from_latents(self, observed, actions):
        # Choice 0 gets the task-relevant patch right but changes background;
        # choice 1 leaves the task-relevant patch wrong and matches background.
        choice=actions[:,-1,0,0]>.1
        candidates=torch.tensor([[0.,1.,1.,1.] if not c else [1.,0.,0.,0.] for c in choice])
        return {'visual':candidates[:,None,:,None], 'proprio':torch.zeros(len(choice),1,1)}
    def goal_cost(self,predicted,goal,proprio_weight):
        return (predicted['visual']-goal['visual']).square().mean((1,2,3))


class PlanningTests(unittest.TestCase):
    def test_focus_changes_ranking_without_privileged_state(self):
        wm=ToyModel();goal={'visual':torch.zeros(1,1,4,1),'proprio':torch.zeros(1,1,1)}
        actions=np.zeros((2,1,5,2),dtype=np.float32);actions[1]=.2
        plain=LatentCEM(wm,horizon=1,candidates=2,elites=1)
        focused=LatentCEM(wm,horizon=1,candidates=2,elites=1,goal_patch_weight=1,goal_patch_count=1)
        focused.goal_patch_indices=torch.tensor([0])
        past=np.empty((1,0,5,2),dtype=np.float32)
        a,_,_=plain.score_candidates(goal,past,actions,goal)
        b,_,_=focused.score_candidates(goal,past,actions,goal)
        self.assertEqual(a.argmin(),1);self.assertEqual(b.argmin(),0)
        focused.forget()
        self.assertEqual(focused.goal_patch_indices.tolist(),[0])

    def test_rejects_misaligned_history(self):
        planner=LatentCEM(ToyModel())
        obs={'visual':torch.zeros(1,3,4,1),'proprio':torch.zeros(1,3,1)}
        with self.assertRaisesRegex(ValueError,'alignment'):
            planner.plan(obs,np.zeros((1,5,2)),obs,np.zeros(4),np.zeros(4))

    def test_residual_is_observed_feature_error(self):
        self.assertEqual(prediction_residual({'visual':torch.ones(1,1,4,1)},
                                             {'visual':torch.zeros(1,1,4,1)}),1.)


if __name__=='__main__':unittest.main()
