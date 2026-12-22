# Fairness

Age, country, and similar fields stay out of the treatment features by default, in the API and in the offer simulator.

The segment audit reports who received which offer and what reward was observed. For each offer it compares the segment that sees it most with the segment that sees it least. `allocation_disparity` is the largest of those gaps: 0 means every segment gets the same mix, and 1 means one segment always gets an offer that another never gets.

Those tables describe allocation. A contextual policy is supposed to treat segments differently, so a gap is a question to look into. It does not show that a policy caused discrimination.
