----------------------------- MODULE RankChange -----------------------------
EXTENDS FiniteSets
CONSTANTS Ranks, RequireAllAcks
VARIABLES phase, installed, decision, frozen
vars == <<phase, installed, decision, frozen>>
Init == /\ phase = [r \in Ranks |-> "paused"]
        /\ installed = [r \in Ranks |-> "base"]
        /\ decision = "pending"
        /\ frozen = FALSE

Prepare(r) == /\ phase[r] = "paused" /\ decision = "pending"
              /\ phase' = [phase EXCEPT ![r] = "prepared"]
              /\ UNCHANGED <<installed, decision, frozen>>
Decide(d) == /\ decision = "pending"
             /\ d = "abort" \/ (\A r \in Ranks : phase[r] = "prepared")
             /\ decision' = d
             /\ UNCHANGED <<phase, installed, frozen>>
Selected == IF decision = "commit" THEN "candidate" ELSE "base"
Ack(r) == /\ decision # "pending" /\ phase[r] \in {"paused", "prepared"}
          /\ installed' = [installed EXCEPT ![r] = Selected]
          /\ phase' = [phase EXCEPT ![r] = "acked"]
          /\ UNCHANGED <<decision, frozen>>
Resume(r) == /\ phase[r] = "acked"
             /\ ~RequireAllAcks \/ (\A i \in Ranks : phase[i] \in {"acked", "resumed"})
             /\ phase' = [phase EXCEPT ![r] = "resumed"]
             /\ UNCHANGED <<installed, decision, frozen>>
Freeze == /\ frozen' = TRUE /\ UNCHANGED <<phase, installed, decision>>
Next == /\ ~frozen
        /\ (\E r \in Ranks : Prepare(r) \/ Ack(r) \/ Resume(r))
           \/ (\E d \in {"commit", "abort"} : Decide(d)) \/ Freeze
Spec == Init /\ [][Next]_vars

ConsistentResume == (\E r \in Ranks : phase[r] = "resumed")
                    => (\A i \in Ranks : installed[i] = Selected /\ phase[i] \in {"acked", "resumed"})
=============================================================================
