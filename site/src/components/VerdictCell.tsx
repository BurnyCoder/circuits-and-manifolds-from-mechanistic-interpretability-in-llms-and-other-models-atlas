// Verdict cell of a replication table. Post-hoc rows show their verdict plus the reason they are not counted; rows that
// a confirmatory test re-ran show that re-test's verdict; audit notes say what a verdict does not show
// (annotations from src/atlas/common/post_hoc.py, same text as the README tables written by atlas.report).
import type { ReplicationResult } from '../lib/types'

export default function VerdictCell({ r }: { r: ReplicationResult }) {
  return (
    <td className={`outcome ${r.verdict}`}>
      {r.verdict}
      {r.post_hoc && <span className="posthoc">post-hoc, not counted: {r.post_hoc}</span>}
      {r.retest && <span className="posthoc">confirmatory re-test: <b className={`outcome ${r.retest}`}>{r.retest}</b></span>}
      {r.note && <span className="posthoc">⚠ {r.note}</span>}
    </td>
  )
}
