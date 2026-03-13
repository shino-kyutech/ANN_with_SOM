int partition(
	bitset<m> *A[],		// array of points to be sorted
	int st, int en,		// represent range A[st], ... , A[en]
	int od,				// order of interest
	int ax,				// axis number to be divided
	bool di				// direction, false -> ascending, true -> descending
)
{
	int i, j;
	i = st - 1;
	j = en + 1;
	while (true) {
		do i = i + 1; while (A[i] [ax] .test (od) == di);
		do j = j - 1; while (A[j] [ax] .test (od) != di);
		if(j < i) return i;	// partition is completed
		swap (A[i], A[j]);
	}
}

void HSort (
	bitset<m> * A[],	// array of points to be sorted
	int st, int en,		// represent range A[st], ... , A[en]
	int od,				// current order of Hilbert curve
	int c,				// axis counter in current order
	bitset<m> & e,		// start positions of axes
	int d,				// axis number of first division on current order
	bool di,			// direction of previous division:
						// false->forward, true ->backward
	int cnt				// number of continuous occurrences of di at same order
)
{
	int p, d2;
	if (en <= st) return;	// nothing to do for empty or singleton
	p = partition (A, st, en, od, (d + c) % n, e.test ( (d + c) % n) );
	if (c == n - 1) {		// simulation done, goto next order
		if (b == 0) return; // no more order to simulate
		d2 = (d + n + n - (di ? 2 : cnt + 2) ) % n;
		e.flip (d2); e.flip((d + c) % n);
		HSort (A, st, p - 1, b - 1, 0, e, d2, false, 0);
		e.flip ((d + c) % n); e.flip(d2); // undo of flips (2 before line)
		d2 = (d + n + n - (di ? cnt + 2 : 2)) % n;
		HSort (A, p, en, b - 1, 0, e, d2, false, 0);
	} else {
		HSort (A, st, p - 1, b, c + 1, e, d, false, di ? 1 : cnt + 1);
		e.flip ((d + c) % n); e.flip((d + c +1) % n);
		HSort (A, p, en, b, c + 1, e, d, true, di ? cnt + 1 : 1);
		e.flip ((d + c +1) % n); e.flip((d + c) % n); // undo of flips
	}
}
