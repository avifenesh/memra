000000000001e120 <inkling_c4_gather_profile::copy::stream_copy::<false>>:
   1e120:	41 57                	push   r15
   1e122:	41 56                	push   r14
   1e124:	41 55                	push   r13
   1e126:	41 54                	push   r12
   1e128:	53                   	push   rbx
   1e129:	49 89 ce             	mov    r14,rcx
   1e12c:	48 89 d3             	mov    rbx,rdx
   1e12f:	49 89 f4             	mov    r12,rsi
   1e132:	49 89 ff             	mov    r15,rdi
   1e135:	4c 8d 6f 3f          	lea    r13,[rdi+0x3f]
   1e139:	49 83 e5 c0          	and    r13,0xffffffffffffffc0
   1e13d:	49 29 fd             	sub    r13,rdi
   1e140:	4c 39 ee             	cmp    rsi,r13
   1e143:	4c 0f 42 ee          	cmovb  r13,rsi
   1e147:	48 89 d6             	mov    rsi,rdx
   1e14a:	4c 89 ea             	mov    rdx,r13
   1e14d:	ff 15 95 3f 05 00    	call   QWORD PTR [rip+0x53f95]        # 720e8 <memcpy@GLIBC_2.14>
   1e153:	4c 89 e0             	mov    rax,r12
   1e156:	4c 29 e8             	sub    rax,r13
   1e159:	48 89 c1             	mov    rcx,rax
   1e15c:	48 83 e1 c0          	and    rcx,0xffffffffffffffc0
   1e160:	48 89 cf             	mov    rdi,rcx
   1e163:	4c 09 ef             	or     rdi,r13
   1e166:	48 85 c9             	test   rcx,rcx
   1e169:	74 2c                	je     1e197 <inkling_c4_gather_profile::copy::stream_copy::<false>+0x77>
   1e16b:	48 c1 e8 05          	shr    rax,0x5
   1e16f:	48 83 e0 fe          	and    rax,0xfffffffffffffffe
   1e173:	48 f7 d8             	neg    rax
   1e176:	4b 8d 0c 2f          	lea    rcx,[r15+r13*1]
   1e17a:	49 01 dd             	add    r13,rbx
   1e17d:	0f 1f 00             	nop    DWORD PTR [rax]
   1e180:	c4 c1 7c 10 45 00    	vmovups ymm0,YMMWORD PTR [r13+0x0]
   1e186:	c5 fd e7 01          	vmovntdq YMMWORD PTR [rcx],ymm0
   1e18a:	48 83 c1 20          	add    rcx,0x20
   1e18e:	49 83 c5 20          	add    r13,0x20
   1e192:	48 ff c0             	inc    rax
   1e195:	75 e9                	jne    1e180 <inkling_c4_gather_profile::copy::stream_copy::<false>+0x60>
   1e197:	4c 89 e2             	mov    rdx,r12
   1e19a:	48 29 fa             	sub    rdx,rdi
   1e19d:	72 2b                	jb     1e1ca <inkling_c4_gather_profile::copy::stream_copy::<false>+0xaa>
   1e19f:	4c 89 f6             	mov    rsi,r14
   1e1a2:	48 29 fe             	sub    rsi,rdi
   1e1a5:	72 39                	jb     1e1e0 <inkling_c4_gather_profile::copy::stream_copy::<false>+0xc0>
   1e1a7:	4d 39 f4             	cmp    r12,r14
   1e1aa:	75 4a                	jne    1e1f6 <inkling_c4_gather_profile::copy::stream_copy::<false>+0xd6>
   1e1ac:	48 01 fb             	add    rbx,rdi
   1e1af:	49 01 ff             	add    r15,rdi
   1e1b2:	4c 89 ff             	mov    rdi,r15
   1e1b5:	48 89 de             	mov    rsi,rbx
   1e1b8:	5b                   	pop    rbx
   1e1b9:	41 5c                	pop    r12
   1e1bb:	41 5d                	pop    r13
   1e1bd:	41 5e                	pop    r14
   1e1bf:	41 5f                	pop    r15
   1e1c1:	c5 f8 77             	vzeroupper
   1e1c4:	ff 25 1e 3f 05 00    	jmp    QWORD PTR [rip+0x53f1e]        # 720e8 <memcpy@GLIBC_2.14>
   1e1ca:	48 8d 0d b7 16 05 00 	lea    rcx,[rip+0x516b7]        # 6f888 <anon.005b9b4a18afc72a0f21253188ea5be5.8.llvm.9919165285517696121>
   1e1d1:	4c 89 e6             	mov    rsi,r12
   1e1d4:	4c 89 e2             	mov    rdx,r12
   1e1d7:	c5 f8 77             	vzeroupper
   1e1da:	ff 15 88 3f 05 00    	call   QWORD PTR [rip+0x53f88]        # 72168 <_DYNAMIC+0x350>
   1e1e0:	48 8d 0d b9 16 05 00 	lea    rcx,[rip+0x516b9]        # 6f8a0 <anon.005b9b4a18afc72a0f21253188ea5be5.9.llvm.9919165285517696121>
   1e1e7:	4c 89 f6             	mov    rsi,r14
   1e1ea:	4c 89 f2             	mov    rdx,r14
   1e1ed:	c5 f8 77             	vzeroupper
   1e1f0:	ff 15 72 3f 05 00    	call   QWORD PTR [rip+0x53f72]        # 72168 <_DYNAMIC+0x350>
   1e1f6:	48 8d 05 bb 16 05 00 	lea    rax,[rip+0x516bb]        # 6f8b8 <anon.005b9b4a18afc72a0f21253188ea5be5.10.llvm.9919165285517696121>
   1e1fd:	48 89 d7             	mov    rdi,rdx
   1e200:	48 89 c2             	mov    rdx,rax
   1e203:	c5 f8 77             	vzeroupper
   1e206:	ff 15 4c 3f 05 00    	call   QWORD PTR [rip+0x53f4c]        # 72158 <_DYNAMIC+0x340>
   1e20c:	cc                   	int3
   1e20d:	cc                   	int3
   1e20e:	cc                   	int3
   1e20f:	cc                   	int3

000000000001eb80 <inkling_c4_gather_profile::copy::stream_copy_wide>:
   1eb80:	41 57                	push   r15
   1eb82:	41 56                	push   r14
   1eb84:	41 55                	push   r13
   1eb86:	41 54                	push   r12
   1eb88:	53                   	push   rbx
   1eb89:	48 89 cb             	mov    rbx,rcx
   1eb8c:	4c 8d 6f 3f          	lea    r13,[rdi+0x3f]
   1eb90:	49 83 e5 c0          	and    r13,0xffffffffffffffc0
   1eb94:	49 29 fd             	sub    r13,rdi
   1eb97:	4c 39 ee             	cmp    rsi,r13
   1eb9a:	4c 0f 42 ee          	cmovb  r13,rsi
   1eb9e:	49 39 cd             	cmp    r13,rcx
   1eba1:	0f 87 96 00 00 00    	ja     1ec3d <inkling_c4_gather_profile::copy::stream_copy_wide+0xbd>
   1eba7:	49 89 d6             	mov    r14,rdx
   1ebaa:	49 89 f4             	mov    r12,rsi
   1ebad:	49 89 ff             	mov    r15,rdi
   1ebb0:	48 89 d6             	mov    rsi,rdx
   1ebb3:	4c 89 ea             	mov    rdx,r13
   1ebb6:	ff 15 2c 35 05 00    	call   QWORD PTR [rip+0x5352c]        # 720e8 <memcpy@GLIBC_2.14>
   1ebbc:	4c 89 e0             	mov    rax,r12
   1ebbf:	4c 29 e8             	sub    rax,r13
   1ebc2:	48 89 c1             	mov    rcx,rax
   1ebc5:	48 83 e1 c0          	and    rcx,0xffffffffffffffc0
   1ebc9:	48 89 cf             	mov    rdi,rcx
   1ebcc:	4c 09 ef             	or     rdi,r13
   1ebcf:	48 85 c9             	test   rcx,rcx
   1ebd2:	74 36                	je     1ec0a <inkling_c4_gather_profile::copy::stream_copy_wide+0x8a>
   1ebd4:	48 c1 e8 06          	shr    rax,0x6
   1ebd8:	48 f7 d8             	neg    rax
   1ebdb:	4b 8d 0c 2f          	lea    rcx,[r15+r13*1]
   1ebdf:	4d 01 f5             	add    r13,r14
   1ebe2:	66 66 66 66 66 2e 0f 	data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   1ebe9:	1f 84 00 00 00 00 00 
   1ebf0:	62 d1 7c 48 10 45 00 	vmovups zmm0,ZMMWORD PTR [r13+0x0]
   1ebf7:	62 f1 7d 48 e7 01    	vmovntdq ZMMWORD PTR [rcx],zmm0
   1ebfd:	48 83 c1 40          	add    rcx,0x40
   1ec01:	49 83 c5 40          	add    r13,0x40
   1ec05:	48 ff c0             	inc    rax
   1ec08:	75 e6                	jne    1ebf0 <inkling_c4_gather_profile::copy::stream_copy_wide+0x70>
   1ec0a:	4c 89 e2             	mov    rdx,r12
   1ec0d:	48 29 fa             	sub    rdx,rdi
   1ec10:	72 40                	jb     1ec52 <inkling_c4_gather_profile::copy::stream_copy_wide+0xd2>
   1ec12:	48 89 de             	mov    rsi,rbx
   1ec15:	48 29 fe             	sub    rsi,rdi
   1ec18:	72 4e                	jb     1ec68 <inkling_c4_gather_profile::copy::stream_copy_wide+0xe8>
   1ec1a:	49 39 dc             	cmp    r12,rbx
   1ec1d:	75 5f                	jne    1ec7e <inkling_c4_gather_profile::copy::stream_copy_wide+0xfe>
   1ec1f:	49 01 fe             	add    r14,rdi
   1ec22:	49 01 ff             	add    r15,rdi
   1ec25:	4c 89 ff             	mov    rdi,r15
   1ec28:	4c 89 f6             	mov    rsi,r14
   1ec2b:	5b                   	pop    rbx
   1ec2c:	41 5c                	pop    r12
   1ec2e:	41 5d                	pop    r13
   1ec30:	41 5e                	pop    r14
   1ec32:	41 5f                	pop    r15
   1ec34:	c5 f8 77             	vzeroupper
   1ec37:	ff 25 ab 34 05 00    	jmp    QWORD PTR [rip+0x534ab]        # 720e8 <memcpy@GLIBC_2.14>
   1ec3d:	48 8d 0d a4 0c 05 00 	lea    rcx,[rip+0x50ca4]        # 6f8e8 <anon.005b9b4a18afc72a0f21253188ea5be5.13.llvm.9919165285517696121>
   1ec44:	31 ff                	xor    edi,edi
   1ec46:	4c 89 ee             	mov    rsi,r13
   1ec49:	48 89 da             	mov    rdx,rbx
   1ec4c:	ff 15 16 35 05 00    	call   QWORD PTR [rip+0x53516]        # 72168 <_DYNAMIC+0x350>
   1ec52:	48 8d 0d a7 0c 05 00 	lea    rcx,[rip+0x50ca7]        # 6f900 <anon.005b9b4a18afc72a0f21253188ea5be5.15.llvm.9919165285517696121>
   1ec59:	4c 89 e6             	mov    rsi,r12
   1ec5c:	4c 89 e2             	mov    rdx,r12
   1ec5f:	c5 f8 77             	vzeroupper
   1ec62:	ff 15 00 35 05 00    	call   QWORD PTR [rip+0x53500]        # 72168 <_DYNAMIC+0x350>
   1ec68:	48 8d 0d a9 0c 05 00 	lea    rcx,[rip+0x50ca9]        # 6f918 <anon.005b9b4a18afc72a0f21253188ea5be5.16.llvm.9919165285517696121>
   1ec6f:	48 89 de             	mov    rsi,rbx
   1ec72:	48 89 da             	mov    rdx,rbx
   1ec75:	c5 f8 77             	vzeroupper
   1ec78:	ff 15 ea 34 05 00    	call   QWORD PTR [rip+0x534ea]        # 72168 <_DYNAMIC+0x350>
   1ec7e:	48 8d 05 ab 0c 05 00 	lea    rax,[rip+0x50cab]        # 6f930 <anon.005b9b4a18afc72a0f21253188ea5be5.17.llvm.9919165285517696121>
   1ec85:	48 89 d7             	mov    rdi,rdx
   1ec88:	48 89 c2             	mov    rdx,rax
   1ec8b:	c5 f8 77             	vzeroupper
   1ec8e:	ff 15 c4 34 05 00    	call   QWORD PTR [rip+0x534c4]        # 72158 <_DYNAMIC+0x340>
   1ec94:	cc                   	int3
   1ec95:	cc                   	int3
   1ec96:	cc                   	int3
   1ec97:	cc                   	int3
   1ec98:	cc                   	int3
   1ec99:	cc                   	int3
   1ec9a:	cc                   	int3
   1ec9b:	cc                   	int3
   1ec9c:	cc                   	int3
   1ec9d:	cc                   	int3
   1ec9e:	cc                   	int3
   1ec9f:	cc                   	int3

