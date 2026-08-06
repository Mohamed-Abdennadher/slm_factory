from pydantic import BaseModel
from typing import List

class HeaderIndexes(BaseModel):
    rows: List[int]
    columns: List[int]