"""Typed graph state. Reducers (operator.add) are used only where several nodes/branches append."""
from operator import add
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    raw_request: str                       
    approve_plan: bool                     
    qa: Annotated[list[dict], add]         
    clarify_rounds: int                    
    needs_clarification: bool              
    pending_questions: list[str]          
    request: dict                         
    search_plan: dict                     
    search_unavailable: bool              
    retry_count: int                      
    postings: list[dict]                  
    extractions: Annotated[list[dict], add] 
    stats: dict                            
    brief: dict                           
    brief_markdown: str                    
    run_notes: Annotated[list[str], add]   
