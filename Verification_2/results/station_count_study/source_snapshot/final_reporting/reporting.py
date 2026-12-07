"""Standalone Greek report, all-start event viewer and separate noise plots."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import h5py
import numpy as np


def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as stream:
        names=list(dict.fromkeys(key for row in rows for key in row))
        writer=csv.DictWriter(stream,fieldnames=names);writer.writeheader();writer.writerows(rows)


def flatten(summary):
    row={k:v for k,v in summary.items() if k!='best'}
    row.update({'best_'+k:v for k,v in summary['best'].items()})
    return row


def case_report(folder:Path,summary:dict)->list[dict]:
    """Display any of the twenty solutions for all hundred events, no truncation."""
    rows=[]
    with h5py.File(folder/'solutions.hd5','r') as handle:
        truth=handle['truth_hypotheses'][:];mask=handle['mask'][:];stations=handle['stations'][:];models=[];parameters=[];records=[]
        for group in handle['starts'].values():
            record=json.loads(group.attrs['metrics_json']);records.append(record)
            rows.append(record);models.append(group['hypotheses'][:].tolist());parameters.append(group['parameters'][:].tolist())
        profile=[json.loads(g.attrs['metrics_json']) for g in handle['profile'].values()]
        singular=handle[f'starts/{summary["best_start"]:03d}/scaled_singular_values'][:]
    write_csv(folder/'starts.csv',rows)
    write_csv(folder/'profile.csv',[{k:v for k,v in r.items() if k!='source_seed_results'} for r in profile])
    payload=json.dumps(dict(truth=truth.tolist(),models=models,records=records,parameters=parameters,mask=mask.tolist(),stations=stations.tolist()))
    body='''<!doctype html><html lang="el"><meta charset="utf-8"><title>Verification 2 — events</title>
<style>body{font:15px/1.5 system-ui;margin:25px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px;text-align:right}pre{white-space:pre-wrap}select{font-size:18px}</style>
<h1>CASE_NAME</h1><p>Όλες οι ανεξάρτητες εκκινήσεις, όλα τα 100 events. X/Y/Z σε km, t₀ σε s.</p>
<label>Εκκίνηση: <select id="start"></select></label><p id="metrics"></p>
<details><summary>Οι ίδιοι δέκα διαθέσιμοι σταθμοί</summary><table><thead><tr><th>Station</th><th>X (km)</th><th>Y (km)</th><th>Z (km)</th></tr></thead><tbody id="stations"></tbody></table></details>
<table><thead><tr><th>Event</th><th>Επιλεγμένοι σταθμοί</th><th>X true</th><th>X estimated</th><th>Y true</th><th>Y estimated</th><th>Z true</th><th>Z estimated</th><th>t₀ true</th><th>t₀ estimated</th><th>Σφάλμα εστίας (m)</th><th>Σφάλμα t₀ (ms)</th></tr></thead><tbody id="events"></tbody></table>
<p><a href="solutions.hd5">Όλα τα μοντέλα, αφίξεις, φάσματα Jacobian, mask και αλήθεια HDF5</a> · <a href="starts.csv">Σύνοψη όλων των εκκινήσεων CSV</a> · <a href="profile.csv">Καμπύλη profile CSV</a></p>
<script>const data=PAYLOAD;const selector=document.getElementById('start');document.getElementById('stations').innerHTML=data.stations.map((p,j)=>'<tr><td>S'+String(j+1).padStart(2,'0')+'</td>'+p.map(x=>'<td>'+x.toFixed(5)+'</td>').join('')+'</tr>').join('');
data.records.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent='Start '+i+(i===BEST?' — μικρότερο παρατηρούμενο SSE':'');selector.appendChild(o)});
function render(){const i=+selector.value,r=data.records[i],models=data.models[i];document.getElementById('metrics').textContent=`V=${r.velocity_km_s.toPrecision(10)} km/s, S=${r.slowness_s_km.toPrecision(10)} s/km, SSE=${r.total_loss_s2.toPrecision(8)} s², RMSE=${r.arrival_rmse_ms.toPrecision(7)} ms, rank=${r.numerical_rank}/401, nullity=${r.nullity}, success=${r.success}; ${r.termination}`;
document.getElementById('events').innerHTML=models.map((h,e)=>{const t=data.truth[e],err=1000*Math.hypot(...h.slice(0,3).map((v,a)=>v-t[a])),selected=data.mask[e].map((yes,j)=>yes?'S'+String(j+1).padStart(2,'0'):null).filter(Boolean).join(', ');let s='<tr><td>E'+String(e+1).padStart(3,'0')+'</td><td>'+selected+'</td>';for(let a=0;a<4;a++)s+='<td>'+t[a].toFixed(6)+'</td><td>'+h[a].toFixed(6)+'</td>';return s+'<td>'+err.toFixed(3)+'</td><td>'+((h[3]-t[3])*1000).toFixed(4)+'</td></tr>'}).join('')}
selector.value=BEST;selector.onchange=render;render();</script></html>'''
    body=body.replace('CASE_NAME',html.escape(summary['case']+f' — θόρυβος {summary["noise_ms"]} ms'))
    body=body.replace('PAYLOAD',payload).replace('BEST',str(summary['best_start']))
    (folder/'events.html').write_text(body,encoding='utf-8')
    return rows


def report(folder:Path,config:dict,summaries:list[dict],*,complete:bool)->None:
    """One final report.html, with all comparisons separated by noise level."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summaries=sorted([dict(r) for r in summaries],key=lambda r:(r['noise_ms'],r['geometry'],11 if r['station_count']=='variable' else r['station_count']))
    all_starts=[]
    for row in summaries:
        sub=folder/row['case']/f'noise_{row["noise_ms"]:03d}_ms'
        records=case_report(sub,row);all_starts.extend(records)
        indices=[i for i,r in enumerate(records) if r['success'] and r['total_loss_s2']<=row['best']['total_loss_s2']+row['equivalent_sse_tolerance_s2']]
        row['equivalent_converged_starts']=len(indices)
        row['equivalent_converged_velocity_span_km_s']=(max(records[i]['velocity_km_s'] for i in indices)-min(records[i]['velocity_km_s'] for i in indices)) if indices else None
        row['equivalent_converged_source_spread_m']=None
        if indices:
            with h5py.File(sub/'solutions.hd5') as h:
                models=np.asarray([h[f'starts/{i:03d}/hypotheses'][:] for i in indices])
            center=models[:,:,:3].mean(axis=0)
            row['equivalent_converged_source_spread_m']=float(1000*np.sqrt(np.mean(np.sum((models[:,:,:3]-center)**2,axis=2),axis=0)).mean())
        row['profile_improved_joint_fit']=bool(row['profile_minimum_sse_s2']<row['best']['total_loss_s2']-max(1e-10,1e-6*row['best']['total_loss_s2']))
    write_csv(folder/'summary.csv',[flatten(r) for r in summaries])
    write_csv(folder/'all_starts.csv',all_starts)
    findings=dict(completed_cases=len(summaries),independent_starts=len(all_starts),
                  converged_starts=sum(bool(r['success']) for r in all_starts),
                  nonconverged_starts=sum(not r['success'] for r in all_starts),
                  cases_with_profile_better_than_joint=[dict(case=r['case'],noise_ms=r['noise_ms'],joint_sse=r['best']['total_loss_s2'],profile_sse=r['profile_minimum_sse_s2']) for r in summaries if r['profile_improved_joint_fit']],
                  case_diagnostics=[{k:r[k] for k in ('case','noise_ms','equivalent_converged_starts','equivalent_converged_velocity_span_km_s','equivalent_converged_source_spread_m')} for r in summaries])
    (folder/'findings.json').write_text(json.dumps(findings,indent=2))
    plots=folder/'figures';plots.mkdir(exist_ok=True)
    for noise in config['noise_ms']:
        local=[r for r in summaries if r['noise_ms']==noise]
        if not local:continue
        fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
        for geometry,style in [('spread','o-'),('clustered','s--')]:
            items=[r for r in local if r['geometry']==geometry]
            full=next((r for r in local if r['station_count']==10),None)
            if geometry=='clustered' and full:items.append(full)
            items.sort(key=lambda r:11 if r['station_count']=='variable' else r['station_count'])
            x=[11 if r['station_count']=='variable' else r['station_count'] for r in items]
            for ax,key,label in zip(axes.flat,
                ['all_starts_median_velocity_error_percent','all_starts_median_mean_hypocenter_error_m',
                 'all_starts_median_origin_rmse_ms','velocity_std_km_s','all_starts_median_arrival_rmse_ms','numerical_rank_max'],
                ['Velocity error (%) — median over starts','Mean hypocenter error (m) — median over starts',
                 'Origin-time RMSE (ms) — median over starts','Recovered V standard deviation (km/s)',
                 'Arrival RMSE (ms) — median over starts','Maximum physical Jacobian rank / 401']):
                ax.plot(x,[r[key] for r in items],style,label=geometry);ax.set_ylabel(label)
        for ax in axes.flat:
            ax.set_xlabel('Stations per event');ax.set_xticks(list(range(2,10))+[10,11],list(map(str,range(2,11)))+['variable'])
            ax.grid(alpha=.3)
        axes[0,0].legend();axes[1,2].axhline(401,color='k',linestyle=':')
        fig.suptitle(f'Verification 2 — noise sigma {noise} ms; {config["starts"]} independent starts')
        fig.savefig(plots/f'noise_{noise:03d}_station_counts.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(14,5),constrained_layout=True)
        for geometry,ax in zip(config['geometries'],axes):
            items=[r for r in local if r['geometry']==geometry]
            full=next((r for r in local if r['station_count']==10),None)
            if geometry=='clustered' and full:items.append(full)
            for row in items:
                with (folder/row['case']/f'noise_{noise:03d}_ms/profile.csv').open() as stream:values=list(csv.DictReader(stream))
                ax.semilogy([float(r['velocity_km_s']) for r in values],
                            [max(float(r['total_loss_s2']),1e-18) for r in values],'.-',label=str(row['station_count']))
                with (folder/row['case']/f'noise_{noise:03d}_ms/starts.csv').open() as stream:starts=list(csv.DictReader(stream))
                ax.scatter([float(r['velocity_km_s']) for r in starts],[max(float(r['total_loss_s2']),1e-18) for r in starts],marker='x',s=12,alpha=.35)
            ax.set_title(geometry);ax.set_xlabel('Common V (km/s)');ax.set_ylabel('Minimum observed SSE over tested source starts (s²)')
            ax.legend(title='Stations',ncol=2);ax.grid(alpha=.3);ax.axvline(5.,color='k',linestyle=':')
        fig.savefig(plots/f'noise_{noise:03d}_velocity_profiles.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(14,5),constrained_layout=True)
        for geometry,ax in zip(config['geometries'],axes):
            items=[r for r in local if r['geometry']==geometry and r['station_count'] in (2,3,4,5,'variable')]
            full=next((r for r in local if r['station_count']==10),None)
            if full:items.append(full)
            for row in items:
                with h5py.File(folder/row['case']/f'noise_{noise:03d}_ms/solutions.hd5') as h:
                    s=h[f'starts/{row["best_start"]:03d}/scaled_singular_values'][:]
                ax.semilogy(np.arange(1,402),np.maximum(s/s[0],1e-18),label=str(row['station_count']))
            ax.axhline(config['diagnostics']['practical_relative_singular_tolerance'],color='k',linestyle=':')
            ax.set_xlabel('Singular-value index (physical 401-column Jacobian)');ax.set_ylabel('Scaled singular value / maximum')
            ax.set_title(geometry);ax.legend(title='Stations',ncol=2);ax.grid(alpha=.3)
        fig.savefig(plots/f'noise_{noise:03d}_singular_values.png',dpi=150);plt.close(fig)
    body=['<!doctype html><html lang="el"><meta charset="utf-8"><title>Verification 2</title>',
          '<style>body{font:15px/1.5 system-ui;margin:30px}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ccc;text-align:right}img{max-width:100%}details{margin:18px 0}code{font-size:14px}</style>',
          '<h1>Verification 2 — Αριθμός και γεωμετρία σταθμών</h1>',
          f'<p>Κατάσταση: {"ολοκληρώθηκαν όλες οι περιπτώσεις" if complete else "μερικά αποτελέσματα"}. Περιπτώσεις: {len(summaries)}. Ανεξάρτητες κοινές αντιστροφές: {len(all_starts)}.</p>',
          '<p>Ακριβώς τα ίδια 100 events, οι 10 διαθέσιμοι σταθμοί, οι πραγματοποιήσεις θορύβου, το πλέγμα 40×40×10 και τα αρχικά bounds του Verification 1. Μία κοινή άγνωστη V/S, συνολικά 401 άγνωστοι. L-BFGS-B με αναλυτικές παραγώγους· χωρίς Optuna, adjoint, regularization ή ανεξάρτητες βραδύτητες ανά voxel.</p>',
          '<p>Οι αρχικές σφαίρες 30% και χρονικά περιθώρια ±20% παραμένουν εκείνα του πλήρους δικτύου των 10 σταθμών. Η μείωση σταθμών αλλάζει μόνο τις παρατηρήσεις, όχι τα bounds. Τα 20 αρχικά φυσικά μοντέλα είναι κοινά σε όλα τα πειράματα· δημιουργούνται μόνο από τον αποθηκευμένο κατάλογο, τα όρια και το seed. Δεν χρησιμοποιείται η αλήθεια για την αναζήτηση ή την επιλογή λύσης.</p>',
          '<p>spread: nested υποσύνολα με ευρεία κάλυψη μέσω farthest-point επιλογής. clustered: nested κοντινοί σταθμοί γύρω από αναπαραγώγιμα επιλεγμένο διαθέσιμο σταθμό. Στη μεταβλητή περίπτωση τα 2–10 πλήθη κατανέμονται ισόρροπα στα 100 events και η επιλογή επιμέρους σταθμών αλλάζει αναπαραγώγιμα ανά event. Το πλήρες δίκτυο των 10 είναι κοινό στις δύο γεωμετρίες και εκτελείται μία φορά.</p>',
          '<p>Loss=άθροισμα τετραγώνων residuals των επιλεγμένων αφίξεων. RMSE=√(Loss/πλήθος επιλεγμένων αφίξεων). Οι τιμές SSE από διαφορετικά πλήθη μετρήσεων δεν συγκρίνονται σαν να είχαν ίδιο πλήθος παρατηρήσεων. Για την ανάκτηση εξετάζουμε σφάλματα V/S, εστιών και χρόνων. Η «καλύτερη» λύση επιλέγεται μόνο από το παρατηρούμενο SSE.</p>',
          '<p>Τα φάσματα αφορούν τον <strong>φυσικό</strong> Jacobian ως προς X/Y/Z/t₀/V, όχι τις μετασχηματισμένες συντεταγμένες του optimizer. Καταγράφονται και οι 401 singular values, με τα αναγκαία μηδενικά όταν υπάρχουν λιγότερες γραμμές. Παρέχεται και φάσμα με κλιμάκωση στηλών βάσει των αρχικών ορίων. Η πρακτική σχετική ανοχή τάξης είναι 10⁻⁸· η machine-rank ανοχή είναι max(M,401)×eps×σmax.</p>',
          '<p>Με 2/3/4 σταθμούς υπάρχουν 200/300/400 μετρήσεις και ο Jacobian έχει τουλάχιστον 201/101/1 διαστάσεις μηδενικού χώρου. Στη μεταβλητή περίπτωση το συνολικό πλήθος μπορεί να υπερβαίνει το 401, αλλά events με λιγότερους από 4 σταθμούς διατηρούν δικές τους μη προσδιορίσιμες παραμέτρους. Ενεργά bounds μπορεί να περιορίζουν τις λύσεις χωρίς να κάνουν τα δεδομένα εγγενώς πλήρους τάξης.</p>',
          '<p>Σχεδόν ισοδύναμες λύσεις: ΔSSE≤max(1% του μικρότερου SSE, M×(0,1 ms)²). Η διασπορά όλων των 20 εκκινήσεων αναφέρεται χωριστά από τη διασπορά όσων έχουν σχεδόν ισοδύναμο ελάχιστο. Μεγαλύτερο SSE ή μη σύγκλιση δεν αποτελεί απόδειξη εγγενούς μη μοναδικότητας.</p>',
          '<p>Profile: κοινό προκαθορισμένο πλέγμα 21 ταχυτήτων στο [3,8] και επιπλέον η καλύτερη παρατηρούμενη κοινή ταχύτητα. Για κάθε σημείο επαναβελτιστοποιούνται όλες οι 400 παράμετροι πηγών από δύο εκκινήσεις. Επειδή τα source blocks είναι ανεξάρτητα όταν η V είναι σταθερή, συνδυάζονται τα καλύτερα blocks και γίνεται νέα πλήρης L-BFGS-B βελτίωση. Τα διαγράμματα δείχνουν το μικρότερο <em>ευρεθέν</em> loss, όχι μαθηματικά πιστοποιημένο global minimum. Οι σταυροί δείχνουν επιπλέον τις 20 τελικές κοινές λύσεις.</p>',
          f'<h2>Σύγκλιση και ερμηνεία</h2><p>Συγκλίνουσες εκκινήσεις: {findings["converged_starts"]}/{len(all_starts)}. Μη συγκλίνουσες ή εξάντληση budget: {findings["nonconverged_starts"]}. Περιπτώσεις όπου το conditional profile βρήκε μικρότερο SSE από την καλύτερη joint εκκίνηση: {len(findings["cases_with_profile_better_than_joint"])}. Αυτές απαιτούν διάκριση μεταξύ αριθμητικής μη σύγκλισης και εγγενούς μη μοναδικότητας.</p>',
          '<p>Η διασπορά ανάμεσα σε διαφορετικές αρχικοποιήσεις δεν είναι posterior ή confidence interval. Το <a href="findings.json">findings.json</a> διαχωρίζει τις σχεδόν ισοδύναμες <strong>συγκλίνουσες</strong> λύσεις και καταγράφει τόσο τη διαφορά V όσο και τη χωρική διασπορά υποκέντρων. Έτσι μπορεί να φανεί μη μοναδικότητα θέσεων ακόμη και όταν οι ταχύτητες συμφωνούν.</p>']
    for noise in config['noise_ms']:
        body.append(f'<h2>Gaussian χρονικός θόρυβος σ={noise} ms</h2>')
        body.append('<table><tr><th>Γεωμετρία</th><th>Σταθμοί</th><th>Παρατηρήσεις</th><th>V best joint (km/s)</th><th>S best joint (s/km)</th><th>Σφάλμα V (%)</th><th>Σφάλμα S (%)</th><th>V mean±std (km/s)</th><th>V min–max (km/s)</th><th>Μικρό ΔSSE /20 (συγκλίνουσες)</th><th>Εύρος V με μικρό ΔSSE</th><th>Μέσο σφάλμα εστίας (m)</th><th>RMSE t₀ (ms)</th><th>Arrival RMSE (ms)</th><th>SSE (s²)</th><th>Rank/nullity</th><th>Converged /20</th><th>Χρόνος joint/profile (s)</th><th>Όλες οι λύσεις</th></tr>')
        for row in summaries:
            if row['noise_ms']!=noise:continue
            b=row['best'];link=f'{row["case"]}/noise_{noise:03d}_ms/events.html'
            values=[row['geometry'],row['station_count'],row['observations'],f'{b["velocity_km_s"]:.9g}',f'{b["slowness_s_km"]:.9g}',
                    f'{b["velocity_error_percent"]:.5g}',f'{b["slowness_error_percent"]:.5g}',
                    f'{row["velocity_mean_km_s"]:.7g} ± {row["velocity_std_km_s"]:.4g}',
                    f'{row["velocity_min_km_s"]:.7g}–{row["velocity_max_km_s"]:.7g}',f'{row["equivalent_starts"]} ({row["equivalent_converged_starts"]} συγκλ.)',
                    f'{row["equivalent_velocity_min_km_s"]:.7g}–{row["equivalent_velocity_max_km_s"]:.7g}',
                    f'{b["mean_hypocenter_error_m"]:.7g}',f'{b["origin_rmse_ms"]:.6g}',f'{b["arrival_rmse_ms"]:.6g}',
                    f'{b["total_loss_s2"]:.6g}',f'{b["numerical_rank"]}/{b["nullity"]}',row['converged_starts'],
                    f'{row["inversion_wall_s"]:.2f} / {row["profile_wall_s"]:.2f}']
            body.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+f'<td><a href="{link}">100 events ×20 starts</a></td></tr>')
        body.append('</table>')
        body.append('<details><summary>Πρακτικά ισοδύναμες συγκλίνουσες λύσεις — ξεχωριστός έλεγχος V και υποκέντρων</summary><table><tr><th>Περίπτωση</th><th>Συγκλίνουσες εντός ΔSSE</th><th>Εύρος V (km/s)</th><th>Μέση χωρική διασπορά λύσεων (m)</th></tr>')
        for row in summaries:
            if row['noise_ms']!=noise:continue
            span=row['equivalent_converged_velocity_span_km_s'];spread=row['equivalent_converged_source_spread_m']
            body.append(f'<tr><td>{row["case"]}</td><td>{row["equivalent_converged_starts"]}</td><td>{"—" if span is None else format(span,".8g")}</td><td>{"—" if spread is None else format(spread,".8g")}</td></tr>')
        body.append('</table></details>')
        body.append(f'<img src="figures/noise_{noise:03d}_station_counts.png"><img src="figures/noise_{noise:03d}_velocity_profiles.png"><img src="figures/noise_{noise:03d}_singular_values.png">')
    body+=['<p><a href="summary.csv">Όλες οι περιπτώσεις CSV</a> · <a href="all_starts.csv">Και οι 1.900 εκκινήσεις CSV</a> · <a href="design.hd5">Masks, αρχικές τιμές και πειραματικός σχεδιασμός</a> · <a href="configuration.yaml">Configuration</a> · <a href="verification.json">Αριθμητικοί έλεγχοι</a></p>',
           '<p>Οι χρόνοι joint/profile είναι αθροίσματα χρόνων βελτιστοποίησης, με παράλληλες ανεξάρτητες περιπτώσεις. Η συνολική wall-clock διάρκεια αναφέρεται χωριστά. Τα αποτελέσματα αφορούν συγκεκριμένη γεωμετρία, seed και τις ίδιες αποθηκευμένες πέντε πραγματοποιήσεις θορύβου.</p></html>']
    (folder/'report.html').write_text('\n'.join(body),encoding='utf-8')
