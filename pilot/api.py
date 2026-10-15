"""Public ABI helpers. No evaluator or implementation dependency."""
from dataclasses import dataclass
from typing import Any

@dataclass
class Weight:
    qW:Any
    b:Any
    z:Any
    sW:Any

    def arrays(self):
        return {'qW':self.qW,'b':self.b,'z':self.z,'sW':self.sW}
