package player

import (
	"math"
	"sort"
	"time"

	"netease-music-mygo/internal/beat"
)

// The tempo of what plays, heard by the beat follower of internal/beat: the
// onsets of forty bands of pitch, autocorrelated for the tempo, then placed
// by the dynamic programme of Ellis 2007 ("Beat Tracking by Dynamic
// Programming"). It follows what plays rather than the whole song, so it
// answers a few seconds in, and again where a seek lands.

const (
	// hearAll is how much sound a look at the tempo hears. Longer than the
	// follower's six seconds: more onsets to line up, so a beat and a half
	// passes for a beat less often.
	hearAll = 8 * time.Second
	// slowest and fastest bound the tempo looked for. Higher than the
	// follower's 180 so that drum and bass at 178 is an answer of its own
	// rather than half of something.
	slowest, fastest = 60.0, 250.0
)

// follow writes the frames decoded, interleaved stereo, from frame at, to the
// beat follower, making it the first time, and holds what it says.
func (s *spectrum) follow(frames []float32, at int64) {
	s.beatMu.Lock()
	defer s.beatMu.Unlock()
	if s.live == nil {
		s.live = beat.NewLive(s.rate)
		s.live.Hear = hearAll
		s.live.MinBPM, s.live.MaxBPM = slowest, fastest
		s.vote.sampledAt = float64(at)/float64(s.rate) - voteEvery
	}
	if n := len(s.live.Write(frames)); n > 0 {
		s.beatN += int64(n)
	}
	now := float64(at) / float64(s.rate)
	if now-s.vote.sampledAt >= voteEvery {
		s.vote.sampledAt = now
		s.vote.step(now, s.live.BPM(), s.live.Confidence())
	}
	// Published for the pane, which reads them every frame without the lock.
	s.bpmVal.Store(math.Float64bits(s.vote.shown))
	s.bpmConf.Store(math.Float64bits(s.live.Confidence()))
	s.rawVal.Store(math.Float64bits(s.live.BPM()))
}

// forget drops what the beat follower heard, as on a seek or another song: it
// was of another place.
func (s *spectrum) forget() {
	s.beatMu.Lock()
	s.live = nil
	s.vote = tempoVote{}
	s.beatN = 0
	s.beatMu.Unlock()
	s.bpmVal.Store(0)
	s.bpmConf.Store(0)
	s.rawVal.Store(0)
}

// ResetBPM drops what the analysis heard of the tempo, so that it hears it
// again from what plays from now on: the listener's right click on the
// number, for a stretch of the song it read wrong.
func (p *Player) ResetBPM() {
	if p.stream == nil {
		return
	}
	if _, spec := p.stream.source(); spec != nil {
		spec.forget()
	}
}

// tempo is the tempo shown: beats a minute, how clearly the follower hears it
// from 0 to 1, and how many beats have fallen, true once there is one.
func (s *spectrum) tempo() (bpm, confidence float64, beats int64, ok bool) {
	s.beatMu.Lock()
	beats = s.beatN
	s.beatMu.Unlock()
	bpm = math.Float64frombits(s.bpmVal.Load())
	confidence = math.Float64frombits(s.bpmConf.Load())
	return bpm, confidence, beats, bpm > 0
}

// rawTempo is what the follower last said, before it is held.
func (s *spectrum) rawTempo() (bpm float64, ok bool) {
	bpm = math.Float64frombits(s.rawVal.Load())
	return bpm, bpm > 0
}

// AnalysisBPM returns the tempo the analysis hears in what plays, in beats a
// minute, how clearly it hears it, from 0 to 1, and how many beats have
// fallen: false until it hears a beat.
func (p *Player) AnalysisBPM() (bpm, confidence float64, beats int64, ok bool) {
	if p.stream == nil {
		return 0, 0, 0, false
	}
	_, spec := p.stream.source()
	if spec == nil {
		return 0, 0, 0, false
	}
	return spec.tempo()
}

// AnalysisBPMRaw returns what the beat follower says before it is held, in
// beats a minute, false until it says one.
func (p *Player) AnalysisBPMRaw() (bpm float64, ok bool) {
	if p.stream == nil {
		return 0, false
	}
	_, spec := p.stream.source()
	if spec == nil {
		return 0, false
	}
	return spec.rawTempo()
}

// How the follower's readings are held.
const (
	// voteSpan is how much of the recent readings are kept, and voteEvery the
	// seconds of sound between them.
	voteSpan  = 12.0
	voteEvery = 0.25
	// voteCap is the readings kept: the span, at the pace they come.
	voteCap = int(voteSpan / voteEvery)
	// voteSure is how clear a reading has to be to be counted: below it the
	// sound is a break, or has no beat in it.
	voteSure = 0.30
	// voteNear is how close a ratio has to be to a metrical relative.
	voteNear = 0.025
	// The shares a class of reading has to fill, in readings and seconds, and
	// how clear they have to be, before the tempo shown moves.
	fastNeed, fastFor, fastSure    = 10, 2.5, 0.40
	slowNeed, slowFor, slowSure    = 36, 9.0, 0.45
	otherNeed, otherFor, otherSure = 24, 6.0, 0.50
	// slowQuiet is how long the pulse shown has to go unheard before a slower
	// reading may take it: a break in the phrase is not a change of tempo.
	slowQuiet = 6.0
)

// voteSample is one reading: what the follower said, at which second of the
// sound, and how clearly.
type voteSample struct {
	at, bpm, conf float64
}

// tempoVote is the tempo shown, and the readings it is shown from.
//
// The follower alternates its readings, a beat and a beat and a half from one
// look to the next, and answers at half or two thirds of the real tempo where
// the drums thin out or the onsets fit both: one reading says little. So a
// class of reading has to fill a share of the last twelve seconds of them
// before the tempo shown moves, and the class of the pulse heard slower has to
// wait longer still, and only while the pulse shown has gone quiet — the sound
// alone cannot say which metrical level is the beat, so moving up is quick and
// moving down is slow.
type tempoVote struct {
	shown     float64
	sampledAt float64
	samples   []voteSample
}

// step takes a reading of bpm, at seconds into the sound, heard as clearly as
// conf says.
func (v *tempoVote) step(at, bpm, conf float64) {
	if bpm <= 0 {
		return
	}
	v.samples = append(v.samples, voteSample{at: at, bpm: bpm, conf: conf})
	if len(v.samples) > voteCap {
		v.samples = v.samples[len(v.samples)-voteCap:]
	}
	if conf < voteSure {
		return
	}
	if v.shown == 0 {
		v.shown = bpm
		return
	}
	var same, fast, slow, other []voteSample
	for _, s := range v.samples {
		if s.conf < voteSure {
			continue
		}
		switch r := s.bpm / v.shown; {
		case nearRatio(r, 1):
			same = append(same, s)
		case nearRatio(r, 1.5), nearRatio(r, 2):
			fast = append(fast, s)
		case nearRatio(r, 0.5), nearRatio(r, 2.0/3), nearRatio(r, 0.75), nearRatio(r, 0.8):
			slow = append(slow, s)
		default:
			other = append(other, s)
		}
	}
	switch {
	case held(fast, fastNeed, fastFor, fastSure):
		v.shown = medianOf(fast)
	case held(other, otherNeed, otherFor, otherSure):
		v.shown = medianOf(other)
	case held(slow, slowNeed, slowFor, slowSure) && at-lastAt(same) > slowQuiet:
		v.shown = medianOf(slow)
	}
}

// nearRatio reports whether r is q, or near it: readings are rounded and
// interpolated, so nothing is exact.
func nearRatio(r, q float64) bool { return math.Abs(r-q) <= voteNear*q }

// held reports whether a class of readings fills the share the tempo shown
// waits for: enough of them, over enough seconds, and clear enough.
func held(class []voteSample, need int, span, sure float64) bool {
	if len(class) < need {
		return false
	}
	var confs []float64
	for _, s := range class {
		confs = append(confs, s.conf)
	}
	if medianFloats(confs) < sure {
		return false
	}
	return class[len(class)-1].at-class[0].at >= span
}

// lastAt is when a class of readings was last heard, or -inf where it never
// was.
func lastAt(class []voteSample) float64 {
	if len(class) == 0 {
		return math.Inf(-1)
	}
	return class[len(class)-1].at
}

// medianOf is the middle of a class of readings, which is the reading the
// class stands for.
func medianOf(class []voteSample) float64 {
	vals := make([]float64, len(class))
	for i, s := range class {
		vals[i] = s.bpm
	}
	return medianFloats(vals)
}

// medianFloats is the middle of the values.
func medianFloats(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	sort.Float64s(vals)
	return vals[len(vals)/2]
}
