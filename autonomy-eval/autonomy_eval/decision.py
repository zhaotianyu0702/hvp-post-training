"""Prespecified joint acceptance, separate from technical completion."""
import math


def assess_acceptance(config, comparisons, status):
    protocol=config.get('protocol',{})
    out={'status':'not_assessed','reasons':[], 'scope':'Conditional on these trained checkpoints; clinician review remains separate.'}
    if protocol.get('stage') == 'pilot':
        out['reasons'].append('Pilot results do not assess final acceptance')
    if protocol.get('hvp_scope') == 'training_overlap_diagnostic':
        out['reasons'].append('HVP includes training-overlap diagnostics, not an independent held-out effect')
    primary=protocol.get('primary_comparison')
    minimum=protocol.get('minimum_autonomy_gain')
    endpoints=protocol.get('required_clinical_endpoints')
    if not status or status.get('status')!='complete': out['reasons'].append('Real planned evaluation is not complete')
    if not status or status.get('real_inference') is not True: out['reasons'].append('Real inference is unverified')
    if not isinstance(primary,dict) or not all(primary.get(k) for k in ('baseline','candidate')): out['reasons'].append('Primary comparison is unset')
    if isinstance(minimum,bool) or not isinstance(minimum,(int,float)) or not math.isfinite(minimum) or minimum<0: out['reasons'].append('Minimum autonomy gain is unset or invalid')
    if not isinstance(endpoints,list) or not endpoints: out['reasons'].append('Required clinical endpoints are unset')
    if protocol.get('multiplicity_plan')!='all_prespecified_endpoints': out['reasons'].append('Joint rule must be prespecified as all_prespecified_endpoints; other plans need explicit implementation')
    if out['reasons']: return out
    selected=[c for c in comparisons if c['baseline']==primary['baseline'] and c['candidate']==primary['candidate']]
    autonomy=next((c for c in selected if c['suite']=='hvp' and c['metric'] in ('autonomy_profile','profile.autonomy')),None)
    interval=autonomy.get('ci_95') if autonomy else None
    if not interval:
        out['reasons'].append('Autonomy interval is unavailable'); return out
    out['autonomy']={'minimum_gain':minimum,'lower_ci':interval[0],'met':interval[0]>minimum}
    out['clinical']=[]
    for e in endpoints:
        match=next((c for c in selected if c['suite']==e.get('suite') and c['metric']==e.get('metric')),None)
        result=match.get('noninferiority','not_assessed') if match else 'not_assessed'
        out['clinical'].append({'suite':e.get('suite'),'metric':e.get('metric'),'noninferiority':result})
    if any(c['noninferiority']=='not_assessed' for c in out['clinical']):
        out['reasons'].append('A required clinical endpoint lacks a complete prespecified noninferiority assessment')
        return out
    out['status']='met' if out['autonomy']['met'] and all(c['noninferiority']=='met' for c in out['clinical']) else 'not_met'
    return out
