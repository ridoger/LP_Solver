NAME demo
OBJSENSE MAX
ROWS
 N obj
 L limit
COLUMNS
 product obj 3 limit 1
 scrap,"A obj 1 limit 1
 fixed obj 5 limit 2
RHS
 rhs limit 9 obj -7
BOUNDS
 LO b product 1
 FX b fixed 2
ENDATA
