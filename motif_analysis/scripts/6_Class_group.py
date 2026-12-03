#!/usr/bin/env python
#coding=utf-8     
#1	chr20	22293567	22293609	41_CTGGAACCAGTGCGCCACCTGATGGTCTTTCCACACATTTCA_11.349_12.52_9.613	12.52_9.613	-
import re
from operator import itemgetter
def clsCounter(motif,cls):
	if motif=='motif123':
		cls[0]+=1
	elif motif=='motif12':
		cls[1]+=1
	elif motif=='motif12\'3':
		cls[2]+=1
	elif motif=='motif12\'':
		cls[3]+=1
	elif motif=='motif13':
		cls[4]+=1
	elif motif=='motif1':
		cls[5]+=1
	elif motif=='motif2\'':
		cls[6]+=1
	elif motif=='motif2\'3':
		cls[7]+=1
	elif motif=='motif2':
		cls[8]+=1
	elif motif=='motif23':
		cls[9]+=1
	elif motif=='motif3':
		cls[10]+=1
	elif motif=='None':
		cls[11]+=1
	return (cls)

ctcf_sites={}
g_class=[]
for i in range(12):
	g_class.append([0,0,0,0,0,0,0,0,0,0,0,0])

#1,chr6,147021404,147021446,41,TGATTTACACAAAACTGCCACTAGAGGGTAGCACAAACTTG,11.4855,13.983,8.988,-,motif1
g1=[]
count=0
for eachLine in open('./fimo/final_split_to_12_groups_motif.csv'):
	count+=1
	if count>1:
		each=eachLine.split(',')
		groupID=int(each[0])
		center=int((int(each[2])+int(each[3]))/2)
		avg_affinity=float(each[6])
		seq=each[5]
		motif=each[10].split()[0]
		if groupID==1:
			g1.append([motif,seq,avg_affinity])
		if re.search('None',each[5]) is None:
			ctcf_sites[(each[1],center)]=(groupID,motif,center)
			g_class[groupID-1]=clsCounter(motif,g_class[groupID-1])
		else:
			print(eachLine)
print(g_class)
for group in g_class:
	sum_group=0
	for motif in group:
		sum_group+=motif
	motif1=group[5]
	print((sum_group-motif1)/sum_group)#flanking motif proportion in each group


print('g1:',len(g1))
g1_sorted=sorted(g1, key=itemgetter(2),reverse=True)
print('g1_sorted:',len(g1_sorted))
g1_class=[]
for i in range(5):
	g1_class.append([0,0,0,0,0,0,0,0,0,0,0,0])
for fold in range(5):#seperate group1 into 5 subgroups
	counter=0
	for i in range(len(g1_sorted)//5):
		motif=g1_sorted[i+fold*len(g1_sorted)//5][0]
		g1_class[fold]=clsCounter(motif,g1_class[fold]);counter+=1
	print(counter)
print(g1_class)
for subgroup in g1_class:
	sum_group=0
	for motif in subgroup:
		sum_group+=motif
	motif1=subgroup[5]
	print((sum_group-motif1)/sum_group)#flanking motif proportion in each subgroup
