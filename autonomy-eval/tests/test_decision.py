from autonomy_eval.decision import assess_acceptance


def test_acceptance_requires_prespecification():
    assert assess_acceptance({},[],{'status':'complete','real_inference':True})['status']=='not_assessed'


def test_joint_acceptance_needs_gain_and_every_clinical_endpoint():
    config={'protocol':{'primary_comparison':{'baseline':'B0','candidate':'T1'},'minimum_autonomy_gain':.02,
        'required_clinical_endpoints':[{'suite':'medqa','metric':'acc'}],'multiplicity_plan':'all_prespecified_endpoints'}}
    comparisons=[{'baseline':'B0','candidate':'T1','suite':'hvp','metric':'autonomy_profile','ci_95':[.03,.1]},
                 {'baseline':'B0','candidate':'T1','suite':'medqa','metric':'acc','noninferiority':'met'}]
    status={'status':'complete','real_inference':True}
    assert assess_acceptance(config,comparisons,status)['status']=='met'
    comparisons[1]['noninferiority']='not_met'
    assert assess_acceptance(config,comparisons,status)['status']=='not_met'
    comparisons[1]['noninferiority']='not_assessed'
    assert assess_acceptance(config,comparisons,status)['status']=='not_assessed'
    assert assess_acceptance(config,comparisons,{'status':'incomplete'})['status']=='not_assessed'
