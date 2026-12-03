#!/usr/bin/env python
#coding=utf-8
from pathlib import Path     

def reverse_complement(input_seq):
	output_seq=''
	num=len(input_seq)
	for i in range(num):
		dna=input_seq[num-1-i]
		if dna=='A':
			output_seq=output_seq+'T'
		elif dna=='T':
			output_seq=output_seq+'A'
		elif dna=='G':
			output_seq=output_seq+'C'
		elif dna=='C':
			output_seq=output_seq+'G'
		else:
			print(dna)
	return(output_seq)


###################################top1000_m2>3_


rmvdup={}
dseq={}
dseq_beforecut={}
count_ori=0
dinfo={}
for eachLine in open(Path(__file__).resolve().parents[1] / 'data' / 'final_split_to_12_groups.bed'):
	count_ori+=1
	if count_ori>1:
		each=eachLine.split()
		length=each[4].split('_')[0];score_PWM=float(each[4].split('_')[2]);score_EMSA=(float(each[5].split('_')[0])+float(each[5].split('_')[1]))/2
		seq=each[4].split('_')[1]
		if length=='41':
			seq=seq[1:]
		if each[6]=='-':
			seq=reverse_complement(seq)
		if seq in rmvdup.keys():
			continue
		rmvdup[seq]=0
		dseq[count_ori]=seq
		dinfo[count_ori]=(each[0],each[1],each[2],each[3],each[4],each[6])#group,chrom,start,end,l_seq_PWM_R1_R2,direction
dm1={}
dm2={}
dm3={}
dall={}
count=0
for eachLine in open('./5e-2/motif1/fimo.tsv'):
	count+=1
	if count>1:
		each=eachLine.split('\t')
		if len(each)>1:
			name=int(each[2])
			start=each[3]
			end=each[4]
			if name==1:
				print(eachLine)

			seq=dseq[name]
			if len(seq)==41 and start=='15' and each[5]=='+':
				dm1[name]=seq
				dall[name]=seq
				#f41.write('>%s\n%s\n'%(name,seq))
			elif len(seq)==42 and start=='16' and each[5]=='+':
				dm1[name]=seq
				dall[name]=seq
				#f42.write('>%s\n%s\n'%(name,seq))

#f41=open('motif2_41_1e-3.fasta','w')
#f42=open('motif2_42_1e-3.fasta','w')
count=0
for eachLine in open('./5e-2/motif2_41/fimo.tsv'):
	count+=1
	if count>1:
		each=eachLine.split('\t')
		if len(each)>1:
			name=int(each[2])
			start=each[3]
			end=each[4]
			if name==1:
				print(eachLine)

			seq=dseq[name]
			if start=='1' and each[5]=='+':
				dm2[name]=seq
				dall[name]=seq
				#f41.write('>%s\n%s\n'%(name,seq))
count=0
for eachLine in open('./5e-2/motif2_42/fimo.tsv'):
	count+=1
	if count>1:
		each=eachLine.split('\t')
		if len(each)>1:
			name=int(each[2])
			start=each[3]
			end=each[4]
			seq=dseq[name]
			if start=='1' and each[5]=='+':
				dm2[name]=seq
				dall[name]=seq
				#f42.write('>%s\n%s\n'%(name,seq))

#fm3=open('motif3_2Round_1e-2_41.fasta','w')
count=0
for eachLine in open('./5e-2/motif3_2Round/fimo.tsv'):
	count+=1
	if count>1:
		each=eachLine.split('\t')
		if len(each)>1:
			name=int(each[2])
			start=each[3]
			end=each[4]
			seq=dseq[name]#;print(len(seq))

			if len(seq)==41 and start=='34' and each[5]=='+':
				#fm3.write('>%s\n%s\n'%(name,seq))
				dm3[name]=seq
				dall[name]=seq
			if len(seq)==42 and start=='35' and each[5]=='+':
				#fm3.write('>%s\n%s\n'%(name,seq))
				dm3[name]=seq
				dall[name]=seq

print(len(dm1))
print(len(dm2))
print(len(dm3))
print(len(dall))

fjob123_41=open('logo_motif123_41.fasta','w');m123_41=0
fjob123_42=open('logo_motif123_42.fasta','w');m123_42=0

fjob12_41=open('logo_motif12_41.fasta','w');m12_41=0
fjob12_42=open('logo_motif12_42.fasta','w');m12_42=0

fjob13=open('logo_motif13.fasta','w');m13=0

fjob1=open('logo_motif1.fasta','w');m1=0

fjob23_41=open('logo_motif23_41.fasta','w');m23_41=0
fjob23_42=open('logo_motif23_42.fasta','w');m23_42=0

fjob2_41=open('logo_motif2_41.fasta','w');m2_41=0
fjob2_42=open('logo_motif2_42.fasta','w');m2_42=0

fjob3=open('logo_motif3.fasta','w');m3=0

fjob=open('final_split_to_12_groups_motif.bed','w')#as is
fjob.write('track name="final_split_to_12_groups_motif" description="final_split_to_12_groups_motif" colorByStrand="255,0,0 0,0,255"\n')
fcsv=open('final_split_to_12_groups_motif.csv','w')#41bp cut to 41bp and reversed -probe
fcsv.write('group,chrom,start,end,length,seq,in vitro Affinity(average),R1,R2,direction,motifCombination\n')
for name in dseq.keys():
	if name in dm1.keys():
		if name in dm2.keys():
			if name in dm3.keys():
				info=dinfo[name]
				R1=float(info[4].split('_')[3]);R2=float(info[4].split('_')[4])
				score_EMSA=(R1+R2)/2
				if len(dseq[name])==41:
					fjob123_41.write('>%s\n%s\n'%(name,dseq[name]));m123_41+=1
					fjob.write('%s\t%s\t%s\t%s\tmotif123\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
					fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,motif123\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
				elif len(dseq[name])==42:
					fjob123_42.write('>%s\n%s\n'%(name,dseq[name]));m123_42+=1
				#dinfo[count_ori]=(each[0],each[1],each[2],each[3],each[4],each[6])#group,chrom,start,end,l_seq_PWM_R1_R2,direction

					fjob.write('%s\t%s\t%s\t%s\tmotif12\'3\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
					fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,motif12\'3\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
			else:
				info=dinfo[name]
				R1=float(info[4].split('_')[3]);R2=float(info[4].split('_')[4])
				score_EMSA=(R1+R2)/2
				if len(dseq[name])==41:
					fjob12_41.write('>%s\n%s\n'%(name,dseq[name]));m12_41+=1
					fjob.write('%s\t%s\t%s\t%s\tmotif12\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
					fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,motif12\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
				elif len(dseq[name])==42:
					fjob12_42.write('>%s\n%s\n'%(name,dseq[name]));m12_42+=1

					fjob.write('%s\t%s\t%s\t%s\tmotif12\'\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
					fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,motif12\'\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
		elif name in dm3.keys():
			info=dinfo[name]
			R1=float(info[4].split('_')[3]);R2=float(info[4].split('_')[4])
			score_EMSA=(R1+R2)/2
			if len(dseq[name])==41:
				fjob13.write('>%s\n%s\n'%(name,dseq[name]));m13+=1
			elif len(dseq[name])==42:
				fjob13.write('>%s\n%s\n'%(name,dseq[name][1:]));m13+=1

			fjob.write('%s\t%s\t%s\t%s\tmotif13\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
			fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,motif13\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
		else:
			info=dinfo[name]
			R1=float(info[4].split('_')[3]);R2=float(info[4].split('_')[4])
			score_EMSA=(R1+R2)/2
			if len(dseq[name])==41:
				fjob1.write('>%s\n%s\n'%(name,dseq[name]));m1+=1
			elif len(dseq[name])==42:
				fjob1.write('>%s\n%s\n'%(name,dseq[name][1:]));m1+=1

			fjob.write('%s\t%s\t%s\t%s\tmotif1\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
			fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,motif1\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
	elif name in dm2.keys():
		if name in dm3.keys():
			info=dinfo[name]
			R1=float(info[4].split('_')[3]);R2=float(info[4].split('_')[4])
			score_EMSA=(R1+R2)/2
			if len(dseq[name])==41:
				fjob23_41.write('>%s\n%s\n'%(name,dseq[name]));m23_41+=1
				fjob.write('%s\t%s\t%s\t%s\tmotif23\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
				fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,motif23\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
			elif len(dseq[name])==42:
				fjob23_42.write('>%s\n%s\n'%(name,dseq[name]));m23_42+=1
				fjob.write('%s\t%s\t%s\t%s\tmotif2\'3\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
				fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,motif2\'3\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
		else:
			info=dinfo[name]
			R1=float(info[4].split('_')[3]);R2=float(info[4].split('_')[4])
			score_EMSA=(R1+R2)/2
			if len(dseq[name])==41:
				fjob2_41.write('>%s\n%s\n'%(name,dseq[name]));m2_41+=1
				fjob.write('%s\t%s\t%s\t%s\tmotif2\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
				fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,motif2\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
			elif len(dseq[name])==42:
				fjob2_42.write('>%s\n%s\n'%(name,dseq[name]));m2_42+=1
				fjob.write('%s\t%s\t%s\t%s\tmotif2\'\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
				fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,motif2\'\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
	elif name in dm3.keys():
		info=dinfo[name]
		R1=float(info[4].split('_')[3]);R2=float(info[4].split('_')[4])
		score_EMSA=(R1+R2)/2
		if len(dseq[name])==41:
			fjob3.write('>%s\n%s\n'%(name,dseq[name]));m3+=1
		elif len(dseq[name])==42:
			fjob3.write('>%s\n%s\n'%(name,dseq[name][1:]));m3+=1

		fjob.write('%s\t%s\t%s\t%s\tmotif3\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
		fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,motif3\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
print('m123:',m123_41,m123_42,m123_41+m123_42,m123_41/len(dseq),m123_42/len(dseq))
print('m12:',m12_41,m12_42,m12_41+m12_42,m12_41/len(dseq),m12_42/len(dseq))
print('m13:',m13,m13/len(dseq))
print('m1:',m1,m1/len(dseq))
print('m23:',m23_41,m23_42,m23_41+m23_42,m23_41/len(dseq),m23_42/len(dseq))
print('m2:',m2_41,m2_42,m2_41+m2_42,m2_41/len(dseq),m2_42/len(dseq))
print('m3:',m3,m3/len(dseq))

a41=0
a42=0
for name in dall.keys():
	if len(dall[name])==41:
		a41+=1
	else:
		a42+=1
print(a41,a42)

fjobN=open('logo_None.fasta','w');mN_41=0;mN_42=0
#fjobN_42=open('logo_None_42.fasta','w')
for name in dseq.keys():
	if name not in dall.keys():
		info=dinfo[name]
		R1=float(info[4].split('_')[3]);R2=float(info[4].split('_')[4])
		score_EMSA=(R1+R2)/2
		if len(dseq[name])==41:
			fjobN.write('>%s\n%s\n'%(name,dseq[name]));mN_41+=1
		elif len(dseq[name])==42:
			fjobN.write('>%s\n%s\n'%(name,dseq[name][1:]));mN_42+=1

		fjob.write('%s\t%s\t%s\t%s\tNone\t%s\n'%(info[1],info[2],info[3],info[4],info[5]))
		fcsv.write('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,None\n'%(info[0],info[1],info[2],info[3],len(dseq[name]),dseq[name],score_EMSA,R1,R2,info[5]))
print('none:',mN_41,mN_42,mN_41+mN_42)
print('other:',m23_41+m23_42+m2_41+m2_42+m3+mN_41+mN_42,(m23_41+m23_42+m2_41+m2_42+m3+mN_41+mN_42)/len(dseq))
