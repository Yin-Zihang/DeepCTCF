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

fALL=open('./fimo/all.fasta','w')#118395
f41=open('./fimo/41_full.fasta','w')
f42=open('./fimo/42_full.fasta','w')
dseq={}
dup=0
count_ori=0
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
		if seq in dseq.keys():
			dup+=1
			continue
		dseq[seq]=0
		motif2=seq[0:9]
		motif1=seq[-27:-8]
		motif3=seq[-8:]
		if length=='41':
			fALL.write('>%s\n%s\n'%(count_ori,seq))
			f41.write('>%s\n%s\n'%(count_ori,seq))
		if length=='42':
			fALL.write('>%s\n%s\n'%(count_ori,seq))
			f42.write('>%s\n%s\n'%(count_ori,seq))
print(dup)#2399

