"""Replace this class. All activation-dependent work belongs in run."""
class Candidate:
    backend='torch'
    event_stream_joined=False  # declaration only; independent evaluator validation required

    def __init__(self,device='cuda'):
        self.device=device

    def prepare(self,weight,static_spec):
        raise NotImplementedError('Implement fixed-weight preparation')

    def run(self,context,task,inputs,Y):
        raise NotImplementedError('Write FP32 Y; task is C1 or C2')

    def release(self,context):
        pass
