function C=v8_configs()
% Paired cap sweeps and explicit structural ablations.
base=struct('label',"",'family',"",'radius',12,'background',"guided",'lowStrength',.65, ...
    'cap',1,'window',128,'spectralStrength',.7,'maxCorrection',.075, ...
    'energyLimit',.18,'edge',true,'chroma',true,'haar',true,'direction',true);
A=repmat(base,1,4);
for k=1:4, A(k).family="A"; end
A(1).label="A_guided12"; A(2).label="A_guided24"; A(2).radius=24;
A(3).label="A_log12"; A(3).background="log";
A(4)=A(3); A(4).label="A_log24"; A(4).radius=24; A(4).lowStrength=.9;
B=repmat(base,1,6);
caps=[1 1.25 1.5 2 1.5 2];
for k=1:numel(B)
    B(k).family="B";
    B(k).cap=caps(k);
    B(k).label="B_cap"+string(caps(k));
end
B(5).label="B_cap1.5_global"; B(5).window=0;
B(6).label="B_cap2_wide"; B(6).window=256;
C=repmat(base,1,6);
for k=1:numel(C), C(k).family="C"; end
C(1).label="C_full"; C(1).cap=1.5;
C(2)=C(1); C(2).label="C_no_haar"; C(2).haar=false;
C(3)=C(1); C(3).label="C_no_direction"; C(3).direction=false;
C(4)=C(1); C(4).label="C_no_boost"; C(4).cap=1;
C(5)=C(1); C(5).label="C_no_chroma"; C(5).chroma=false;
C(6)=C(1); C(6).label="C_no_edge"; C(6).edge=false;
C=[A B C];
end
